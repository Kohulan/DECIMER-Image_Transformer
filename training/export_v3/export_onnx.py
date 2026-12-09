"""Export a DECIMER 3 (decimer3_jax) checkpoint to the ONNX model folder that DECIMER/v3/model.py loads, check it,
and pack it.

Needs: the DECIMER_V3 source tree on PYTHONPATH (decimer3_jax), this repository importable (it is put on sys.path
here, for the DECIMER.v3 check), and jax, flax, orbax-checkpoint, jax2onnx, onnx, onnxruntime, pillow (+ the
DECIMER package requirements). See README.md for the exact command used for the 853k development model.

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/path/to/DECIMER_V3 python training/export_v3/export_onnx.py \\
        --checkpoint CKPT/853000 --run-config CKPT/run_config.json --vocab vocab_chembl37_mg4.json \\
        --out OUT_DIR --check-tfrecord TFRECORD_DIR [--fp16]

Writes OUT_DIR/<name>/ (encoder.onnx, encoder.onnx.data, step.onnx, step.onnx.data, decimer3.json). Then the
built-in check: DECIMER.v3.model.V3OnnxModel on that folder must give exactly the token ids of the JAX float32
greedy decode on N check images. Only if it passes: OUT_DIR/<name>.zip, OUT_DIR/<name>.zip.sha256 and
OUT_DIR/<name>.json (summary). A failed check exits non-zero and writes no zip.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # before any import: DECIMER_V3 and the repository stay free of __pycache__

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import v3export as vx  # noqa: E402

FILES = ("encoder.onnx", "encoder.onnx.data", "step.onnx", "step.onnx.data", "decimer3.json")
ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="orbax checkpoint step folder (e.g. …/853000)")
    src.add_argument("--params", help="params .npz (flattened 'a/b/c' keys) instead of a checkpoint")
    ap.add_argument("--run-config", required=True, help="run_config.json of the training run")
    ap.add_argument("--vocab", required=True, help="the run's base vocabulary JSON (mg4: {'tokens': [...]})")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--name", default="decimer_v3_onnx", help="model folder / zip name")
    ap.add_argument("--preset", default=vx.PRESET, help="decimer3_jax config preset of the run")
    ap.add_argument("--postprocess", default="hybrid_c,p2", help="post-processing rules for decimer3.json")
    ap.add_argument("--postprocess-note", default="", help="note on the post-processing rules")
    ap.add_argument("--m7-rules", default="",
                    help="with m7 in --postprocess: the m7 rules to apply, comma list in "
                         "DECIMER.v3.postfix_m7.ORDER order (required with m7)")
    ap.add_argument("--model-note", default="", help="the 'model' text of decimer3.json")
    ap.add_argument("--checkpoint-label", default="",
                    help="checkpoint name in the 'source' text (default: derived from --checkpoint / --params)")
    ap.add_argument("--fp16", action="store_true",
                    help="store the weights as float16 (inputs/outputs stay float32); checked like the fp32 graphs")
    chk = ap.add_mutually_exclusive_group(required=True)
    chk.add_argument("--check-tfrecord", help="folder of benchmark *.tfrecord files (decimer3_jax image records)")
    chk.add_argument("--check-images", help="folder of image files (package preprocessing: trim_image)")
    ap.add_argument("--check-n", type=int, default=16, help="number of check images")
    ap.add_argument("--max-logit-diff", type=float, default=1e-2,
                    help="fail if the step-0 logits of ONNX and JAX differ by more than this")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads for the check")
    return ap.parse_args(argv)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_config(args, cfg, vocab_path: Path) -> dict:
    from decimer3_jax import coordtext
    base = json.loads(vocab_path.read_text())["tokens"]
    clash = [t for t in coordtext.TOKENS if t in base]
    if clash:
        raise ValueError(f"coordinate-block tokens already in the vocabulary: {clash}")
    tokens = list(base) + list(coordtext.TOKENS)              # = decimer3_jax data.load_vocab (coord_tokens=True)
    if not cfg.data.coord_tokens:
        raise ValueError("run without data.coord_tokens: this exporter assumes the coordinate-block tokens")
    if len(tokens) != cfg.model.vocab_size:
        raise ValueError(f"{len(base)} vocab + {len(coordtext.TOKENS)} block tokens = {len(tokens)}, "
                         f"but run_config model.vocab_size = {cfg.model.vocab_size}")
    label = args.checkpoint_label or (f"{Path(args.checkpoint).resolve().parent.name} step "
                                      f"{Path(args.checkpoint).resolve().name}" if args.checkpoint
                                      else Path(args.params).name)
    return {
        "model": args.model_note or f"DECIMER 3, checkpoint {label}",
        "source": f"{vocab_path.name} (ids 0-{len(base) - 1}) + decimer3_jax.coordtext.TOKENS "
                  f"(ids {len(base)}-{len(tokens) - 1}), as data.load_vocab with data.coord_tokens=True; "
                  f"checkpoint {label}",
        "mg4_sha256": sha256(vocab_path),
        "tokens": tokens,
        "pad_id": tokens.index("<pad>"),
        "start_id": tokens.index("<start>"),
        "end_id": tokens.index("<end>"),
        "coord_block_first_id": len(base),                     # = train.coord_base
        "max_decode_steps": int(cfg.data.seq_len),             # evaluate.py: greedy_decode(max_steps=seq_len)
        "image_size": int(cfg.model.encoder.image_size),
        "postprocess": [r.strip() for r in args.postprocess.split(",") if r.strip()],
        "postprocess_note": args.postprocess_note,
        **m7_rules_entry(args),
    }


def m7_rules_entry(args) -> dict:
    """{"m7_rules": [...]} if the m7 rules are used, else {}. The names must be rules of
    DECIMER.v3.postfix_m7, given in its ORDER."""
    postprocess = [r.strip() for r in args.postprocess.split(",") if r.strip()]
    names = [r.strip() for r in args.m7_rules.split(",") if r.strip()]
    if "m7" not in postprocess:
        if names:
            raise SystemExit("--m7-rules needs m7 in --postprocess")
        return {}
    from DECIMER.v3.postfix_m7 import ORDER
    if not names:
        raise SystemExit("m7 in --postprocess needs --m7-rules (for example R1a,R1b,R1c,R2,R3)")
    unknown = [n for n in names if n not in ORDER]
    if unknown or names != [n for n in ORDER if n in names]:
        raise SystemExit(f"--m7-rules must name rules of {ORDER} in that order, not {names}")
    return {"m7_rules": names}


def export(cfg, model, params, folder: Path, cache_len: int) -> dict:
    """encoder.onnx and step.onnx (fp32) into folder, always with accurate_norms."""
    import jax
    import jax.numpy as jnp
    from jax2onnx import to_onnx
    encode_fast, step_fast = vx.make_fast_fns(model, params, cache_len)
    size, nl = cfg.model.encoder.image_size, cfg.model.decoder.depth
    img = jax.ShapeDtypeStruct((1, size, size, 3), jnp.float32)
    with vx.accurate_norms():
        n_img = jax.eval_shape(encode_fast, img)[0].shape[3]
    ksh, vsh, cksh, cvsh = vx.fast_cache_shapes(cfg, n_img, cache_len)
    sds = lambda s: jax.ShapeDtypeStruct(s, jnp.float32)  # noqa: E731
    caches = [sds(ksh)] * nl + [sds(vsh)] * nl + [sds(cksh)] * nl + [sds(cvsh)] * nl
    cnames = [f"{t}{i}" for t in ("k", "v", "ck", "cv") for i in range(nl)]
    jobs = {
        "encoder": (encode_fast, [img], ["image"], cnames[2 * nl:]),
        "step": (step_fast, [jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32)] + caches,
                 ["token", "pos"] + cnames,
                 ["logits"] + [f"k_row{i}" for i in range(nl)] + [f"v_row{i}" for i in range(nl)]),
    }
    info = {"image_tokens": int(n_img)}
    for name, (fn, inputs, in_names, out_names) in jobs.items():
        path = folder / f"{name}.onnx"
        t = time.time()
        with vx.accurate_norms():
            to_onnx(fn, inputs, model_name=f"decimer3_{name}", return_mode="file", output_path=str(path),
                    input_names=in_names, output_names=out_names)
        info[f"{name}_export_s"] = round(time.time() - t, 1)
        print(f"exported {path.name} in {info[f'{name}_export_s']} s", flush=True)
    return info


def to_fp16(folder: Path) -> None:
    """Weights as float16 (onnxruntime.transformers.float16, default op block list), graph inputs/outputs float32."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    for name in ("encoder", "step"):
        path = folder / f"{name}.onnx"
        m16 = convert_float_to_float16(onnx.load(str(path)), keep_io_types=True, disable_shape_infer=True)
        for f in (path, folder / f"{name}.onnx.data"):
            f.unlink()
        onnx.save(m16, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=f"{name}.onnx.data")
        print(f"converted {path.name} to float16", flush=True)


def check(args, cfg, model, params, folder: Path, config: dict) -> dict:
    """V3OnnxModel (the package) vs the JAX float32 greedy decode, token ids on every check image; step-0 logits."""
    import onnxruntime as ort
    from DECIMER.v3.model import V3OnnxModel
    size = cfg.model.encoder.image_size
    if args.check_tfrecord:
        inputs = vx.tfrecord_inputs(args.check_tfrecord, args.check_n, size)
    else:
        inputs = vx.image_inputs(args.check_images, args.check_n)
    if len(inputs) < args.check_n:
        raise ValueError(f"only {len(inputs)} check images found, --check-n is {args.check_n}")
    ref = vx.jax_greedy(model, params, config["max_decode_steps"], config["start_id"], config["end_id"],
                        len(config["tokens"]))
    onnx_model = V3OnnxModel(folder, threads=args.threads)
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = args.threads, 1
    enc = ort.InferenceSession(str(folder / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
    step = ort.InferenceSession(str(folder / "step.onnx"), so, providers=["CPUExecutionProvider"])
    kin = {i.name: i for i in step.get_inputs()}
    kdt = np.float16 if "float16" in kin["k0"].type else np.float32
    nl = cfg.model.decoder.depth
    rows, n_same, worst = [], 0, 0.0
    for name, x in inputs:
        j_ids, j_l0 = ref(x)
        j_ids = vx.trim_ids(np.asarray(j_ids), config["end_id"])
        o_ids = onnx_model.decode_ids(x[0])
        cross = enc.run(None, {"image": x})
        feed = {f"ck{i}": cross[i] for i in range(nl)} | {f"cv{i}": cross[nl + i] for i in range(nl)}
        feed |= {f"k{i}": np.zeros(kin["k0"].shape, kdt) for i in range(nl)}
        feed |= {f"v{i}": np.zeros(kin["v0"].shape, kdt) for i in range(nl)}
        feed |= {"token": np.array([config["start_id"]], np.int32), "pos": np.array(0, np.int32)}
        o_l0 = step.run(["logits"], feed)[0][0]
        v = len(config["tokens"])
        diff = float(np.abs(o_l0[:v] - np.asarray(j_l0)[:v]).max())
        same = bool(np.array_equal(j_ids, o_ids))
        n_same += same
        worst = max(worst, diff)
        row = {"image": name, "same_ids": same, "tokens": int(len(o_ids)), "step0_max_abs_logit_diff": diff}
        if not same:
            k = min(len(j_ids), len(o_ids))
            d = np.nonzero(j_ids[:k] != o_ids[:k])[0]
            row["first_diff_step"] = int(d[0]) if len(d) else k
        rows.append(row)
        print(f"check {name}: same ids {same} ({len(o_ids)} tokens), step-0 max |logit diff| {diff:.2e}", flush=True)
    ok = n_same == len(inputs) and worst <= args.max_logit_diff
    return {"passed": ok, "images": len(inputs), "same_ids": n_same, "max_step0_logit_diff": worst,
            "max_logit_diff_allowed": args.max_logit_diff,
            "input": f"tfrecord {args.check_tfrecord}" if args.check_tfrecord else f"images {args.check_images}",
            "rows": rows}


def write_zip(out: Path, folder: Path) -> Path:
    zip_path = out / f"{folder.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for file in FILES:
            info = zipfile.ZipInfo(f"{folder.name}/{file}", date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16   # regular file, rw-r--r--
            with open(folder / file, "rb") as src, archive.open(info, "w", force_zip64=True) as dst:
                for block in iter(lambda: src.read(1 << 20), b""):
                    dst.write(block)
    return zip_path


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax
    t0 = time.time()
    out = Path(args.out)
    folder = out / args.name
    folder.mkdir(parents=True, exist_ok=True)
    for stale in [folder / f for f in FILES] + [out / f"{args.name}{s}" for s in (".zip", ".zip.sha256", ".json", ".check_failed.json")]:
        if stale.exists():   # jax2onnx APPENDS to an existing .data file: always start from empty files
            stale.unlink()

    cfg = vx.make_cfg(args.run_config, args.preset, "float32")
    from decimer3_jax.models import Decimer3
    model = Decimer3(cfg.model)
    params = vx.restore_params(args.checkpoint) if args.checkpoint else vx.load_params_npz(args.params)
    n_params = vx.check_params(cfg, model, params)
    params = jax.device_put(params)
    print(f"params: {n_params / 1e6:.2f} M, all float32, shapes match the run_config model", flush=True)
    config = build_config(args, cfg, Path(args.vocab))
    (folder / "decimer3.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n")

    info = export(cfg, model, params, folder, config["max_decode_steps"])
    if args.fp16:
        to_fp16(folder)
    result = check(args, cfg, model, params, folder, config)
    summary = {"name": args.name, "fp16": args.fp16, "params_m": round(n_params / 1e6, 2), **info,
               "check": result, "sizes": {f: (folder / f).stat().st_size for f in FILES},
               "versions": versions(), "seconds": round(time.time() - t0, 1),
               "args": {k: v for k, v in vars(args).items()}}
    if not result["passed"]:
        (out / f"{args.name}.check_failed.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"CHECK FAILED: {result['same_ids']}/{result['images']} images with the same ids, step-0 logit diff "
              f"{result['max_step0_logit_diff']:.2e}; no zip written", flush=True)
        return 1
    zip_path = write_zip(out, folder)
    digest = sha256(zip_path)
    (out / f"{zip_path.name}.sha256").write_text(f"{digest}  {zip_path.name}\n")
    summary.update(zip=zip_path.name, zip_bytes=zip_path.stat().st_size, sha256=digest)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"CHECK PASSED: {result['same_ids']}/{result['images']} images, step-0 logit diff "
          f"{result['max_step0_logit_diff']:.2e}\nwrote {zip_path} sha256 {digest}", flush=True)
    return 0


def versions() -> dict:
    import importlib.metadata as md
    out = {}
    for pkg in ("jax", "flax", "orbax-checkpoint", "jax2onnx", "onnx", "onnxruntime", "numpy"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


if __name__ == "__main__":
    sys.exit(main())
