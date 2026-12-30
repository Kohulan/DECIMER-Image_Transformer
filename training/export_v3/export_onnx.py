"""Export a DECIMER 3 (decimer3_jax) checkpoint to the ONNX model folder that DECIMER/v3/model.py loads, check it,
and pack it.

Needs: the DECIMER_V3 source tree on PYTHONPATH (decimer3_jax), this repository importable (it is put on sys.path
here, for the DECIMER.v3 check), and jax, flax, orbax-checkpoint, jax2onnx, onnx, onnxruntime, pillow (+ the
DECIMER package requirements). See README.md for the exact commands used for the release models.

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
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import v3export as vx  # noqa: E402

FILES = ("encoder.onnx", "encoder.onnx.data", "step.onnx", "step.onnx.data", "decimer3.json")
VERSIONS = ("jax", "flax", "orbax-checkpoint", "jax2onnx", "onnx", "onnxruntime", "numpy")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vx.add_source_args(ap, "decimer_v3_onnx")
    vx.add_config_args(ap)
    ap.add_argument("--fp16", action="store_true",
                    help="store the weights as float16 (inputs/outputs stay float32); checked like the fp32 graphs")
    vx.add_check_args(ap, "ONNX")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads for the check")
    return ap.parse_args(argv)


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
    """V3OnnxModel (the package) vs the JAX float32 greedy decode, token ids on every check image; step-0 logits
    from the raw encoder and step graphs."""
    import onnxruntime as ort
    from DECIMER.v3.model import V3OnnxModel
    onnx_model = V3OnnxModel(folder, threads=args.threads)
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = args.threads, 1
    enc = ort.InferenceSession(str(folder / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
    step = ort.InferenceSession(str(folder / "step.onnx"), so, providers=["CPUExecutionProvider"])
    kin = {i.name: i for i in step.get_inputs()}
    kdt = np.float16 if "float16" in kin["k0"].type else np.float32
    nl = cfg.model.decoder.depth

    def step0_logits(x):
        cross = enc.run(None, {"image": x})
        feed = {f"ck{i}": cross[i] for i in range(nl)} | {f"cv{i}": cross[nl + i] for i in range(nl)}
        feed |= {f"k{i}": np.zeros(kin["k0"].shape, kdt) for i in range(nl)}
        feed |= {f"v{i}": np.zeros(kin["v0"].shape, kdt) for i in range(nl)}
        feed |= {"token": np.array([config["start_id"]], np.int32), "pos": np.array(0, np.int32)}
        return step.run(["logits"], feed)[0][0]

    return vx.run_check(args, cfg, model, params, config, "ONNX", lambda x: onnx_model.decode_ids(x[0]),
                        step0_logits)


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax
    t0 = time.time()
    out, folder = vx.output_paths(args, FILES)
    cfg = vx.make_cfg(args.run_config, args.preset, "float32")
    model, params, n_params = vx.load_model(args, cfg)
    params = jax.device_put(params)
    config = vx.build_config(args, cfg, Path(args.vocab))
    (folder / "decimer3.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n")

    info = export(cfg, model, params, folder, config["max_decode_steps"])
    if args.fp16:
        to_fp16(folder)
    result = check(args, cfg, model, params, folder, config)
    summary = {"name": args.name, "fp16": args.fp16, "params_m": round(n_params / 1e6, 2), **info,
               "check": result, "sizes": {f: (folder / f).stat().st_size for f in FILES},
               "versions": vx.versions(VERSIONS), "seconds": round(time.time() - t0, 1),
               "args": dict(vars(args))}
    return vx.finish(args, out, folder, FILES, summary)


if __name__ == "__main__":
    sys.exit(main())
