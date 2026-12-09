"""Building blocks for exporting a DECIMER 3 (decimer3_jax) checkpoint to the ONNX files of DECIMER/v3/model.py.

Needs the DECIMER_V3 source tree on PYTHONPATH (it provides decimer3_jax: config presets, the flax model, coordtext)
and jax, flax, orbax-checkpoint, jax2onnx, onnx, onnxruntime. Nothing here imports tensorflow: the check images are
read from tfrecords with a small protobuf reader and decoded with Pillow.

Contents:
- make_cfg: the training config = preset + every field of the run's run_config.json
- restore_params / load_params_npz: the model params (float32) from an orbax checkpoint step or a .npz
- accurate_norms: export-time GroupNorm / LayerNorm (mandatory, see its docstring)
- make_fast_fns / fast_cache_shapes: the encoder and "fast layout" decoder-step functions that are exported
- jax_greedy: the JAX reference greedy decode (train.greedy_decode step body)
- tfrecord_inputs / image_inputs: model inputs for the parity check
"""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import types
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True   # DECIMER_V3 is read-only: never write __pycache__ into it

PRESET = "hybrid_m_attn_m7_scratch"


# ------------------------------------------------------------------------------------------------ config / params
def make_cfg(run_config: str, preset: str = PRESET, dtype: str = "float32"):
    """decimer3_jax config: preset, then every field of run_config.json (unknown fields are an error); only
    model.dtype is overridden (export and check run in float32)."""
    from decimer3_jax.config import get_config
    cfg = get_config(preset)
    rc = json.loads(Path(run_config).read_text())

    def apply(node, d, path):
        for k, v in d.items():
            if not hasattr(node, k):
                raise KeyError(f"run_config field not in the decimer3_jax Config: {path}{k}")
            cur = getattr(node, k)
            if isinstance(v, dict):
                apply(cur, v, f"{path}{k}.")
            elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
                setattr(node, k, type(cur)(v))
            else:
                setattr(node, k, v)

    apply(cfg, rc, "")
    cfg.model.dtype = dtype
    return cfg


def _param_shapes(cfg, model):
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    e = cfg.model.encoder
    shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0),
                            jax.ShapeDtypeStruct((1, e.image_size, e.image_size, 3), jnp.float32),
                            jax.ShapeDtypeStruct((1, 8), jnp.int32))["params"]
    return flatten_dict(shapes)


def check_params(cfg, model, params) -> int:
    """Same key set, shapes and float32 dtype as the model built from cfg. Returns the parameter count."""
    from flax.traverse_util import flatten_dict
    flat, want = flatten_dict(params), _param_shapes(cfg, model)
    if set(flat) != set(want):
        raise ValueError(f"parameter keys differ from the model: {sorted(set(flat) ^ set(want))[:10]}")
    for k, s in want.items():
        if tuple(flat[k].shape) != tuple(s.shape) or flat[k].dtype != np.float32:
            raise ValueError(f"parameter {'/'.join(k)}: {flat[k].shape} {flat[k].dtype}, model wants {s.shape} float32")
    return int(sum(v.size for v in flat.values()))


def restore_params(checkpoint: str):
    """Only the params of an orbax checkpoint step (StandardCheckpointHandler state {params, opt_state, step}),
    as numpy float32. `checkpoint` is the step folder (…/853000) or its default/ item folder."""
    import jax
    import orbax.checkpoint as ocp
    path = Path(checkpoint)
    if (path / "default").is_dir():
        path = path / "default"
    ckptr = ocp.PyTreeCheckpointer()
    meta = ckptr.metadata(str(path))
    tree = meta.item_metadata.tree if hasattr(meta, "item_metadata") else meta.tree
    pmeta = tree["params"]
    restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), pmeta)
    item = jax.tree.map(lambda _: np.zeros((), np.float32), pmeta)
    got = ckptr.restore(str(path), args=ocp.args.PyTreeRestore(item={"params": item},
                                                               restore_args={"params": restore_args},
                                                               partial_restore=True))
    return jax.tree.map(np.asarray, got["params"])


def load_params_npz(path: str):
    """Params saved flattened with "a/b/c" keys (np.savez)."""
    from flax.traverse_util import unflatten_dict
    with np.load(path) as z:
        return unflatten_dict({tuple(k.split("/")): z[k] for k in z.files})


# ------------------------------------------------------------------------------------------------ accurate norms
def _nested_mean(x, axes):
    """Mean over `axes` as a chain of single-axis means (largest axis first)."""
    import jax.numpy as jnp
    for ax in sorted(axes, reverse=True):
        x = jnp.mean(x, axis=ax, keepdims=True)
    return x


def _accurate_moments(x, axes):
    """Mean (plus one correction pass) and two-pass variance, both from nested means."""
    m = _nested_mean(x, axes)
    m = m + _nested_mean(x - m, axes)
    d = x - m
    return m, _nested_mean(d * d, axes)


def _accurate_norm_classes():
    import flax.linen as nn
    import jax
    import jax.numpy as jnp

    class GroupNorm(nn.Module):   # drop-in for nn.GroupNorm as models._norm uses it (NHWC, group_size or num_groups)
        num_groups: int | None = 32
        group_size: int | None = None
        epsilon: float = 1e-6
        scale_init: object = nn.initializers.ones
        bias_init: object = nn.initializers.zeros

        @nn.compact
        def __call__(self, x):
            c = x.shape[-1]
            gs = self.group_size if self.group_size is not None else c // self.num_groups
            xr = x.astype(jnp.float32).reshape(x.shape[:-1] + (c // gs, gs))
            m, v = _accurate_moments(xr, tuple(range(1, xr.ndim - 2)) + (xr.ndim - 1,))
            y = ((xr - m) * jax.lax.rsqrt(v + self.epsilon)).reshape(x.shape)
            scale = self.param("scale", self.scale_init, (c,), jnp.float32)
            bias = self.param("bias", self.bias_init, (c,), jnp.float32)
            return (y * scale + bias).astype(x.dtype)

    class LayerNorm(nn.Module):   # drop-in for nn.LayerNorm() (last axis, scale and bias)
        epsilon: float = 1e-6

        @nn.compact
        def __call__(self, x):
            c = x.shape[-1]
            xf = x.astype(jnp.float32)
            m, v = _accurate_moments(xf, (xf.ndim - 1,))
            y = (xf - m) * jax.lax.rsqrt(v + self.epsilon)
            scale = self.param("scale", nn.initializers.ones, (c,), jnp.float32)
            bias = self.param("bias", nn.initializers.zeros, (c,), jnp.float32)
            return (y * scale + bias).astype(x.dtype)

    return GroupNorm, LayerNorm


class accurate_norms:
    """Context manager used for EVERY export (there is deliberately no switch to turn it off).

    Inside it, decimer3_jax.models sees a proxy of its `nn` module whose GroupNorm and LayerNorm are plain-jnp
    re-implementations with the same parameters (scale, bias) and the same maths as flax (eps 1e-6, statistics in
    float32, y = (x - mean) * rsqrt(var + eps) * scale + bias), but the mean and the two-pass variance are taken as
    chains of single-axis means. Nothing on disk changes; the proxy is removed on exit.

    Why: jax2onnx lowers flax's norms to one ReduceMean over all reduced axes and flax's default "fast" variance
    E[x^2] - E[x]^2. In onnxruntime's float32 ReduceMean that loses precision when a group's mean is much larger than
    its spread, which white image backgrounds cause (a stage-1 GroupNorm group has 256*256*8 = 524k values). With the
    real m7 853k weights the stock export was 0.2-1.7 % off in the encoder (first-step logits 0.02-0.04 off); with
    this re-implementation the ORT encoder is 5e-7 (relative) from a float64 JAX reference, closer than JAX float32.
    Random weights do not show the problem."""

    def __enter__(self):
        import flax.linen as nn
        from decimer3_jax import models
        gn, ln = _accurate_norm_classes()
        proxy = types.ModuleType("nn_accurate_norms")
        proxy.__dict__.update({k: getattr(nn, k) for k in dir(nn) if not k.startswith("__")})
        proxy.GroupNorm, proxy.LayerNorm = gn, ln
        self._models, self._orig = models, models.nn
        models.nn = proxy
        return self

    def __exit__(self, *exc):
        self._models.nn = self._orig
        return False


# ------------------------------------------------------------------------------------------------ exported functions
def make_fast_fns(model, params, cache_len: int):
    """(encode_fast, step_fast). Head-major caches: K (B,H,hd,L), V (B,H,L,hd); image K (B,H,hd,N), V (B,H,N,hd).
    The step attends over the old cache (positions < pos) plus the new row and returns only the new rows; the caller
    writes them into its buffers. Reuses the model's own projections, QK-norm, RoPE, RMSNorm, SwiGLU and tied
    logits; must be kept in step with decimer3_jax.models DecoderLayer.step / TextDecoder.step."""
    import jax
    import jax.numpy as jnp
    from decimer3_jax.models import Decimer3, rope
    p = {"params": params}
    rb = model.cfg.decoder.rope_base

    def encode_fast(images):
        memory = model.apply(p, images, method=Decimer3.encode)
        cache = model.apply(p, memory, cache_len, method=Decimer3.init_cache)
        cks = [lc["ck"].transpose(0, 2, 3, 1) for lc in cache["layers"]]   # (B, H, hd, N)
        cvs = [lc["cv"].transpose(0, 2, 1, 3) for lc in cache["layers"]]   # (B, H, N, hd)
        return (*cks, *cvs)

    def step_fast(token, pos, *caches):
        n = len(caches) // 4
        ks, vs, cks, cvs = caches[:n], caches[n:2 * n], caches[2 * n:3 * n], caches[3 * n:]

        def f(m):
            dec = m.dec
            b = token.shape[0]
            x = dec.embed(token[:, None])
            positions = jnp.full((b, 1), pos, jnp.int32)
            new_k, new_v = [], []
            for i, layer in enumerate(dec.layers):
                sa, ca = layer.self_attn, layer.cross_attn
                hd = ks[i].shape[2]
                h = layer.norm_sa(x)
                k1, v1 = sa.project_kv(h, positions, rb)                       # (B, 1, H, hd)
                q = sa.query(h)
                if sa.qk_norm:
                    q = sa.q_norm(q)
                q = rope(q, positions, rb).transpose(0, 2, 1, 3)               # (B, H, 1, hd)
                k1t, v1t = k1.transpose(0, 2, 3, 1), v1.transpose(0, 2, 1, 3)  # (B, H, hd, 1), (B, H, 1, hd)
                scale = 1.0 / np.sqrt(hd)
                lo = jnp.matmul(q, ks[i]) * scale                              # (B, H, 1, L) old cache
                cache_l = ks[i].shape[3]
                lo = jnp.where((jnp.arange(cache_l) < pos)[None, None, None, :], lo, jnp.finfo(jnp.float32).min)
                ln = jnp.matmul(q, k1t) * scale                                # (B, H, 1, 1) new row
                w = jax.nn.softmax(jnp.concatenate([lo, ln], axis=-1), axis=-1)
                o = jnp.matmul(w[..., :cache_l], vs[i]) + w[..., cache_l:] * v1t
                x = x + sa.out(o.transpose(0, 2, 1, 3))
                qc = ca.query(layer.norm_ca(x))
                if ca.qk_norm:
                    qc = ca.q_norm(qc)
                wc = jax.nn.softmax(jnp.matmul(qc.transpose(0, 2, 1, 3), cks[i]) * scale, axis=-1)  # (B, H, 1, N)
                x = x + ca.out(jnp.matmul(wc, cvs[i]).transpose(0, 2, 1, 3))
                x = x + layer.mlp(layer.norm_mlp(x))
                new_k.append(k1t)
                new_v.append(v1t)
            logits = dec.embed.attend(dec.final_norm(x).astype(jnp.float32))[:, 0]
            return (logits, *new_k, *new_v)

        return model.apply(p, method=f)

    return encode_fast, step_fast


def fast_cache_shapes(cfg, n_img: int, cache_len: int, batch: int = 1):
    d = cfg.model.decoder
    hd = d.width // d.heads
    return ((batch, d.heads, hd, cache_len), (batch, d.heads, cache_len, hd),
            (batch, d.heads, hd, n_img), (batch, d.heads, n_img, hd))


# ------------------------------------------------------------------------------------------------ JAX reference
def jax_greedy(model, params, max_steps: int, start_id: int, end_id: int, vocab_size: int):
    """jit-compiled reference decode for ONE image (1, S, S, 3) with the stock flax model (no accurate_norms):
    the step body of decimer3_jax train.greedy_decode (argmax over the first vocab_size logits, stop after <end>),
    in a while_loop that stops at <end> instead of always running max_steps (same ids; checked against
    greedy_decode itself on 8 images, all 512 positions). Returns (ids (max_steps,) int32 with 0 after <end>,
    step-0 logits (Vpad,) float32)."""
    import jax
    import jax.numpy as jnp
    from decimer3_jax.models import Decimer3, padded_vocab
    p = {"params": params}
    col = jnp.arange(padded_vocab(model.cfg)) < vocab_size

    def run(images):
        memory = model.apply(p, images, method=Decimer3.encode)
        cache = model.apply(p, memory, max_steps, method=Decimer3.init_cache)
        logits0, _ = model.apply(p, jnp.full((1,), start_id, jnp.int32), jnp.int32(0), cache,
                                 method=Decimer3.decode_step)

        def cond(c):
            pos, _, _, done, _ = c
            return (pos < max_steps) & ~jnp.all(done)

        def body(c):
            pos, tok, cache, done, out = c
            logits, cache = model.apply(p, tok, pos, cache, method=Decimer3.decode_step)
            nxt = jnp.argmax(jnp.where(col, logits, -1e9), axis=-1).astype(jnp.int32)
            nxt = jnp.where(done, 0, nxt)
            done = done | (nxt == end_id)
            return pos + 1, nxt, cache, done, out.at[:, pos].set(nxt)

        init = (jnp.int32(0), jnp.full((1,), start_id, jnp.int32), cache, jnp.zeros((1,), bool),
                jnp.zeros((1, max_steps), jnp.int32))
        out = jax.lax.while_loop(cond, body, init)[4]
        return out[0], logits0[0]

    return jax.jit(run)


def trim_ids(ids, end_id: int) -> np.ndarray:
    """greedy_decode row -> the ids up to and including <end> (all of them when there is no <end>)."""
    ids = np.asarray(ids)
    w = np.nonzero(ids == end_id)[0]
    return ids[: w[0] + 1] if len(w) else ids


# ------------------------------------------------------------------------------------------------ check inputs
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            ln, i = _varint(b, i)
            v = b[i:i + ln]
            i += ln
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"protobuf wire type {wt}")
        yield f, wt, v


def example_bytes(buf: bytes) -> dict:
    """The bytes_list features of a tf.train.Example: {name: [bytes, ...]}."""
    out = {}
    for f, _, feats in _fields(buf):                 # Example.features
        if f != 1:
            continue
        for f2, _, entry in _fields(feats):          # Features.feature map entry
            if f2 != 1:
                continue
            name, val = None, b""
            for f3, _, x in _fields(entry):
                if f3 == 1:
                    name = bytes(x).decode()
                elif f3 == 2:
                    val = x
            for f4, _, lst in _fields(val):
                if f4 == 1:                          # bytes_list
                    out[name] = [bytes(v) for ff, _, v in _fields(lst) if ff == 1]
    return out


def read_tfrecord(path):
    with open(path, "rb") as fh:
        while True:
            head = fh.read(8)
            if not head:
                return
            n = struct.unpack("<Q", head)[0]
            fh.read(4)
            data = fh.read(n)
            fh.read(4)
            yield data


def png_to_input(png: bytes, size: int) -> np.ndarray:
    """decimer3_jax data._parse in eval (size 512): decode_png(channels=3) / 127.5 - 1. Pillow's RGB decode equals
    tf.io.decode_png here (checked bit for bit on 80 benchmark records)."""
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.uint8)
    if a.shape != (size, size, 3):
        raise ValueError(f"tfrecord image is {a.shape}, the model needs ({size}, {size}, 3)")
    return (a.astype(np.float32) / 127.5 - 1.0)[None]


def tfrecord_inputs(folder: str, n: int, size: int):
    """[(name, input (1,S,S,3))] for the first n records of the *.tfrecord files in folder (sorted, in file order,
    as decimer3_jax.evaluate reads them)."""
    out = []
    for f in sorted(Path(folder).glob("*.tfrecord")):
        for idx, rec in enumerate(read_tfrecord(f)):
            if len(out) >= n:
                return out
            ex = example_bytes(rec)
            name = ex.get("struct_id", [b""])[0].decode() or f"{f.name}:{idx}"
            out.append((name, png_to_input(ex["image_raw"][0], size)))
    return out


def image_inputs(folder: str, n: int):
    """[(name, input)] for the first n image files in folder (sorted), with the package preprocessing
    (DECIMER.v3.prep.trim_image + to_model_input)."""
    from DECIMER.v3 import prep
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)[:n]
    return [(p.name, prep.to_model_input(prep.trim_image(str(p)))[None]) for p in files]
