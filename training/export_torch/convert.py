"""Convert a DECIMER 3 (decimer3_jax) checkpoint to the PyTorch model folder that DECIMER/v3/torch_model.py
loads, check it against the JAX model, and pack it.

Needs: the DECIMER_V3 source tree on PYTHONPATH (decimer3_jax), this repository importable (it is put on sys.path
here), and jax, flax, orbax-checkpoint (to read the checkpoint and run the JAX reference), torch, safetensors,
pillow (+ the DECIMER package requirements; onnxruntime only for --compare-onnx). See README.md for the exact
commands used for the release models.

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/path/to/DECIMER_V3 python training/export_torch/convert.py \\
        --checkpoint CKPT/853000 --run-config CKPT/run_config.json --vocab vocab_chembl37_mg4.json \\
        --decimer3-json ONNX_FOLDER/decimer3.json --out OUT_DIR --name decimer_v3_torch \\
        --check-tfrecord TFRECORD_DIR [--compare-onnx ONNX_FOLDER]

Writes OUT_DIR/<name>/ (model.safetensors, decimer3.json). Then the built-in check: DECIMER.v3.torch_model.V3TorchModel
on that folder must give exactly the token ids of the JAX float32 greedy decode on N check images, with step-0
logits within --max-logit-diff. Only if it passes: OUT_DIR/<name>.zip, OUT_DIR/<name>.zip.sha256 and
OUT_DIR/<name>.json (summary). A failed check exits non-zero and writes no zip.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # before any import: DECIMER_V3 and the repository stay free of __pycache__

import argparse  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "training" / "export_v3"))
sys.path.insert(0, str(REPO))

import export_onnx as eo  # noqa: E402  (build_config, sha256)
import v3export as vx  # noqa: E402

from DECIMER.v3 import torch_model as tm  # noqa: E402

FILES = (tm.WEIGHTS_FILE, "decimer3.json")
ZIP_DATE = (2026, 1, 1, 0, 0, 0)
# decimer3.json fields that follow from the vocabulary and the run config (checked when --decimer3-json is given)
DERIVED = ("tokens", "pad_id", "start_id", "end_id", "coord_block_first_id", "max_decode_steps", "image_size")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="orbax checkpoint step folder (e.g. …/853000)")
    src.add_argument("--params", help="params .npz (flattened 'a/b/c' keys) instead of a checkpoint")
    ap.add_argument("--run-config", required=True, help="run_config.json of the training run")
    ap.add_argument("--vocab", required=True, help="the run's base vocabulary JSON (mg4: {'tokens': [...]})")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--name", default="decimer_v3_torch", help="model folder / zip name")
    ap.add_argument("--preset", default=vx.PRESET, help="decimer3_jax config preset of the run")
    ap.add_argument("--decimer3-json",
                    help="copy this decimer3.json (normally the one of the ONNX export of the same checkpoint, so "
                         "that both backends use the same rules); its token list and ids are checked against "
                         "--vocab and --run-config. Without it, decimer3.json is built from the options below, "
                         "as training/export_v3/export_onnx.py builds it")
    ap.add_argument("--postprocess", default="hybrid_c,p2", help="post-processing rules for decimer3.json")
    ap.add_argument("--postprocess-note", default="", help="note on the post-processing rules")
    ap.add_argument("--m7-rules", default="", help="with m7 in --postprocess: the m7 rules to apply (see export_onnx)")
    ap.add_argument("--model-note", default="", help="the 'model' text of decimer3.json")
    ap.add_argument("--checkpoint-label", default="", help="checkpoint name in the 'source' text")
    chk = ap.add_mutually_exclusive_group(required=True)
    chk.add_argument("--check-tfrecord", help="folder of benchmark *.tfrecord files (decimer3_jax image records)")
    chk.add_argument("--check-images", help="folder of image files (package preprocessing: trim_image)")
    ap.add_argument("--check-n", type=int, default=16, help="number of check images")
    ap.add_argument("--max-logit-diff", type=float, default=1e-2,
                    help="fail if the step-0 logits of torch and JAX differ by more than this")
    ap.add_argument("--compare-onnx", help="also decode the check images with this ONNX model folder (report only)")
    ap.add_argument("--threads", type=int, default=4, help="torch / onnxruntime threads for the check")
    return ap.parse_args(argv)


def arch_from_cfg(cfg) -> dict:
    """The "decimer3_arch" metadata for a decimer3_jax config. Fails for configs that _torch_net does not
    implement (it implements the one architecture of the DECIMER 3 release models)."""
    from decimer3_jax import models
    e, d, m = cfg.model.encoder, cfg.model.decoder, cfg.model
    need = {
        "model.encoder.backbone": (e.backbone, "vit"),
        "model.encoder.cnn": (e.cnn, "stem"),
        "model.encoder.raw_cnn": (e.raw_cnn, False),
        "model.encoder.ms_fusion": (e.ms_fusion, True),
        "model.encoder.rope2d": (e.rope2d, True),
        "model.decoder.style": (d.style, "decimer3"),
        "model.decoder.mamba_attn_every": (d.mamba_attn_every, 0),
        "model.bond_head": (m.bond_head, False),
        "model.coord_head": (m.coord_head, False),
    }
    bad = {k: v for k, (v, want) in need.items() if v != want}
    if not e.layerscale > 0:
        bad["model.encoder.layerscale"] = e.layerscale
    if not e.registers > 0:
        bad["model.encoder.registers"] = e.registers
    if bad:
        raise SystemExit(f"this architecture is not implemented by DECIMER/v3/_torch_net.py: {bad}")
    mult = e.cnn_width_mult
    stages = [[kind, int(expand), int(stride), int(models._round_ch(ch * mult)), int(layers)]
              for kind, expand, stride, ch, layers in models.EFFNETV2[e.cnn_arch][: e.stem_stages]]
    stride = 2 * int(np.prod([s[2] for s in stages]))
    if stride != 16 or e.image_size % 16:
        raise SystemExit(f"CNN stride {stride} and image size {e.image_size}: _torch_net needs stride 16")
    return {
        "format": tm.ARCH_FORMAT,
        "image_size": int(e.image_size),
        "stem_channels": int(models._round_ch(24 * mult)),
        "group_size": 8,                                   # models._norm: GroupNorm(group_size=8)
        "cnn_stages": stages,
        "enc_width": int(e.width), "enc_depth": int(e.depth), "enc_heads": int(e.heads),
        "enc_mlp_dim": int(e.mlp_dim), "enc_qk_norm": bool(e.qk_norm), "registers": int(e.registers),
        "rope2d_base": float(inspect.signature(models.rope2d).parameters["base"].default),
        "dec_width": int(d.width), "dec_depth": int(d.depth), "dec_heads": int(d.heads),
        "dec_mlp_dim": int(d.mlp_dim), "dec_qk_norm": bool(d.qk_norm), "rope_base": float(d.rope_base),
        "vocab_padded": int(models.padded_vocab(m)),
        "max_len": int(cfg.data.seq_len),
    }


def make_config(args, cfg) -> dict:
    built = eo.build_config(args, cfg, Path(args.vocab))
    if not args.decimer3_json:
        return built
    given = json.loads(Path(args.decimer3_json).read_text())
    diff = [k for k in DERIVED if given.get(k) != built[k]]
    if diff:
        raise SystemExit(f"{args.decimer3_json} differs from the vocabulary / run config in {diff}")
    return given


def write_weights(path: Path, state: dict, arch: dict) -> None:
    from safetensors.numpy import save_file
    if path.exists():
        path.unlink()
    save_file(state, str(path), metadata={tm.ARCH_METADATA: json.dumps(arch, sort_keys=True)})


def check(args, cfg, model, params, folder: Path, config: dict) -> dict:
    """V3TorchModel (the package) vs the JAX float32 greedy decode: token ids on every check image; step-0 logits."""
    size = cfg.model.encoder.image_size
    if args.check_tfrecord:
        inputs = vx.tfrecord_inputs(args.check_tfrecord, args.check_n, size)
    else:
        inputs = vx.image_inputs(args.check_images, args.check_n)
    if len(inputs) < args.check_n:
        raise ValueError(f"only {len(inputs)} check images found, --check-n is {args.check_n}")
    ref = vx.jax_greedy(model, params, config["max_decode_steps"], config["start_id"], config["end_id"],
                        len(config["tokens"]))
    # the check against JAX runs on the CPU, also on a machine with a GPU
    torch_model = tm.V3TorchModel(folder, threads=args.threads, device="cpu")
    onnx_model = None
    if args.compare_onnx:
        from DECIMER.v3.model import V3OnnxModel
        onnx_model = V3OnnxModel(args.compare_onnx, threads=args.threads)
    v = len(config["tokens"])
    rows, n_same, n_onnx, worst = [], 0, 0, 0.0
    for name, x in inputs:
        j_ids, j_l0 = ref(x)
        j_ids = vx.trim_ids(np.asarray(j_ids), config["end_id"])
        t = time.time()
        t_ids = torch_model.decode_ids(x[0])
        t_s = time.time() - t
        t_l0 = torch_model.step0_logits(x[0])
        diff = float(np.abs(t_l0[:v] - np.asarray(j_l0)[:v]).max())
        same = bool(np.array_equal(j_ids, t_ids))
        n_same += same
        worst = max(worst, diff)
        row = {"image": name, "same_ids": same, "tokens": int(len(t_ids)), "step0_max_abs_logit_diff": diff,
               "torch_decode_s": round(t_s, 2)}
        if not same:
            k = min(len(j_ids), len(t_ids))
            d = np.nonzero(j_ids[:k] != t_ids[:k])[0]
            row["first_diff_step"] = int(d[0]) if len(d) else k
        if onnx_model is not None:
            row["same_ids_as_onnx"] = bool(np.array_equal(onnx_model.decode_ids(x[0]), t_ids))
            n_onnx += row["same_ids_as_onnx"]
        rows.append(row)
        print(f"check {name}: same ids {same} ({len(t_ids)} tokens, {t_s:.1f} s), step-0 max |logit diff| "
              f"{diff:.2e}" + (f", same as ONNX {row['same_ids_as_onnx']}" if onnx_model else ""), flush=True)
    ok = n_same == len(inputs) and worst <= args.max_logit_diff
    out = {"passed": ok, "images": len(inputs), "same_ids": n_same, "max_step0_logit_diff": worst,
           "max_logit_diff_allowed": args.max_logit_diff,
           "input": f"tfrecord {args.check_tfrecord}" if args.check_tfrecord else f"images {args.check_images}",
           "rows": rows}
    if onnx_model is not None:
        out.update(onnx_folder=args.compare_onnx, same_ids_as_onnx=n_onnx)
    return out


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


def versions() -> dict:
    import importlib.metadata as md
    out = {}
    for pkg in ("torch", "safetensors", "jax", "flax", "orbax-checkpoint", "numpy", "onnxruntime"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax
    t0 = time.time()
    out = Path(args.out)
    folder = out / args.name
    folder.mkdir(parents=True, exist_ok=True)
    for stale in [folder / f for f in FILES] + [out / f"{args.name}{s}" for s in (".zip", ".zip.sha256", ".json", ".check_failed.json")]:
        if stale.exists():
            stale.unlink()

    cfg = vx.make_cfg(args.run_config, args.preset, "float32")
    arch = arch_from_cfg(cfg)
    from decimer3_jax.models import Decimer3
    model = Decimer3(cfg.model)
    params = vx.restore_params(args.checkpoint) if args.checkpoint else vx.load_params_npz(args.params)
    n_params = vx.check_params(cfg, model, params)
    print(f"params: {n_params / 1e6:.2f} M, all float32, shapes match the run_config model", flush=True)
    from flax.traverse_util import flatten_dict
    state = tm.flax_to_torch({"/".join(k): v for k, v in flatten_dict(params).items()})
    # the state dict must be exactly the network's (names and shapes), before anything is written
    net = tm.build_network(arch)
    want = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    got = {k: tuple(v.shape) for k, v in state.items()}
    if want != got:
        raise SystemExit(f"converted parameters do not fit _torch_net: missing {sorted(set(want) - set(got))[:5]}, "
                         f"extra {sorted(set(got) - set(want))[:5]}, shape differences "
                         f"{[k for k in want if k in got and want[k] != got[k]][:5]}")
    del net
    write_weights(folder / tm.WEIGHTS_FILE, state, arch)
    config = make_config(args, cfg)
    (folder / "decimer3.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {folder / tm.WEIGHTS_FILE} ({len(state)} tensors) and decimer3.json", flush=True)

    params = jax.device_put(params)
    result = check(args, cfg, model, params, folder, config)
    summary = {"name": args.name, "params_m": round(n_params / 1e6, 2), "arch": arch, "check": result,
               "sizes": {f: (folder / f).stat().st_size for f in FILES}, "versions": versions(),
               "seconds": round(time.time() - t0, 1), "args": {k: v for k, v in vars(args).items()}}
    if not result["passed"]:
        (out / f"{args.name}.check_failed.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"CHECK FAILED: {result['same_ids']}/{result['images']} images with the same ids, step-0 logit diff "
              f"{result['max_step0_logit_diff']:.2e}; no zip written", flush=True)
        return 1
    zip_path = write_zip(out, folder)
    digest = eo.sha256(zip_path)
    (out / f"{zip_path.name}.sha256").write_text(f"{digest}  {zip_path.name}\n")
    summary.update(zip=zip_path.name, zip_bytes=zip_path.stat().st_size, sha256=digest)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"CHECK PASSED: {result['same_ids']}/{result['images']} images, step-0 logit diff "
          f"{result['max_step0_logit_diff']:.2e}\nwrote {zip_path} sha256 {digest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
