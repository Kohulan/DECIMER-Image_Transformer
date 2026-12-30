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
from pathlib import Path  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "training" / "export_v3"))
sys.path.insert(0, str(REPO))

import v3export as vx  # noqa: E402

from DECIMER.v3 import torch_model as tm  # noqa: E402

FILES = (tm.WEIGHTS_FILE, "decimer3.json")
VERSIONS = ("torch", "safetensors", "jax", "flax", "orbax-checkpoint", "numpy", "onnxruntime")
# decimer3.json fields that follow from the vocabulary and the run config (checked when --decimer3-json is given)
DERIVED = ("tokens", "pad_id", "start_id", "end_id", "coord_block_first_id", "max_decode_steps", "image_size")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vx.add_source_args(ap, "decimer_v3_torch")
    ap.add_argument("--decimer3-json",
                    help="copy this decimer3.json (normally the one of the ONNX export of the same checkpoint, so "
                         "that both backends use the same rules); its token list and ids are checked against "
                         "--vocab and --run-config. Without it, decimer3.json is built from the options below, "
                         "as training/export_v3/export_onnx.py builds it")
    vx.add_config_args(ap)
    vx.add_check_args(ap, "torch")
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
    built = vx.build_config(args, cfg, Path(args.vocab))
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
    """V3TorchModel (the package) vs the JAX float32 greedy decode: token ids on every check image; step-0 logits.
    With --compare-onnx also whether that ONNX folder gives the same ids (report only)."""
    # the check against JAX runs on the CPU, also on a machine with a GPU
    torch_model = tm.V3TorchModel(folder, threads=args.threads, device="cpu")
    extra, n_onnx = None, [0]
    if args.compare_onnx:
        from DECIMER.v3.model import V3OnnxModel
        onnx_model = V3OnnxModel(args.compare_onnx, threads=args.threads)

        def same_as_onnx(x, ids, row):
            row["same_ids_as_onnx"] = bool(np.array_equal(onnx_model.decode_ids(x[0]), ids))
            n_onnx[0] += row["same_ids_as_onnx"]
            return f", same as ONNX {row['same_ids_as_onnx']}"

        extra = same_as_onnx

    result = vx.run_check(args, cfg, model, params, config, "torch", lambda x: torch_model.decode_ids(x[0]),
                          lambda x: torch_model.step0_logits(x[0]), extra)
    if args.compare_onnx:
        result.update(onnx_folder=args.compare_onnx, same_ids_as_onnx=n_onnx[0])
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax
    t0 = time.time()
    out, folder = vx.output_paths(args, FILES)
    cfg = vx.make_cfg(args.run_config, args.preset, "float32")
    arch = arch_from_cfg(cfg)
    model, params, n_params = vx.load_model(args, cfg)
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
               "sizes": {f: (folder / f).stat().st_size for f in FILES}, "versions": vx.versions(VERSIONS),
               "seconds": round(time.time() - t0, 1), "args": dict(vars(args))}
    return vx.finish(args, out, folder, FILES, summary)


if __name__ == "__main__":
    sys.exit(main())
