"""The optional PyTorch backend of DECIMER 3: predict_SMILES(..., backend="torch").

The offline tests need no model files; those marked needs_torch need torch and
safetensors (pip install decimer[torch]) and are skipped without them. The tests
marked model use the real models (DECIMER_MODEL_DIR or the download).
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import DECIMER.decimer as decimer_module
from DECIMER import load_models
from DECIMER import predict_SMILES
from DECIMER.v3 import torch_model as tm

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
HAVE_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "safetensors"))
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="needs torch and safetensors")
V3_NAMES = ("DECIMER_3", "DECIMER_3_NC", "DECIMER_3_TORCH", "DECIMER_3_NC_TORCH")


# ---------------------------------------------------------------------------
# Package wiring (fake models, no torch needed)
# ---------------------------------------------------------------------------
class FakeV3:
    max_steps = 512
    postprocess_rules = ()

    def __init__(self, text):
        self.text = text

    def predict_text(self, model_input):
        return self.text, False


@pytest.fixture
def fakes(monkeypatch):
    loads = []
    texts = {"DECIMER_3": "<cxsmi>CO</cxsmi>", "DECIMER_3_NC": "<cxsmi>CCO</cxsmi>",
             "DECIMER_3_TORCH": "<cxsmi>CN</cxsmi>", "DECIMER_3_NC_TORCH": "<cxsmi>CCN</cxsmi>"}
    for name, text in texts.items():
        monkeypatch.setitem(decimer_module._lazy_loaders, name,
                            lambda name=name, text=text: loads.append(name) or FakeV3(text))
    for name in V3_NAMES:
        vars(decimer_module).pop(name, None)
    yield SimpleNamespace(loads=loads)
    for name in V3_NAMES:
        vars(decimer_module).pop(name, None)


def test_backend_torch_uses_the_torch_models(fakes):
    assert predict_SMILES(IMAGE) == "CO"
    assert predict_SMILES(IMAGE, backend="torch") == "CN"
    assert predict_SMILES(IMAGE, model="v3-nc", backend="torch") == "CCN"
    assert predict_SMILES(IMAGE, hand_drawn=True, backend="torch") == "CN"
    assert fakes.loads == ["DECIMER_3", "DECIMER_3_TORCH", "DECIMER_3_NC_TORCH"]


def test_load_models_with_the_torch_backend(fakes):
    load_models(backend="torch")
    load_models(backend="torch", hand_drawn=True)
    assert fakes.loads == ["DECIMER_3_TORCH"]
    with pytest.raises(ValueError, match="backend"):
        load_models(backend="tensorflow")


def test_bad_backend_and_v2_with_torch_fail_before_anything_loads(fakes, monkeypatch):
    with pytest.raises(ValueError, match="backend"):
        predict_SMILES(IMAGE, backend="tensorflow")
    with pytest.raises(ValueError, match="TensorFlow only"):
        predict_SMILES(IMAGE, model="v2", backend="torch")
    with pytest.raises(ValueError, match="TensorFlow only"):
        predict_SMILES(IMAGE, confidence=True, backend="torch")
    monkeypatch.setattr(decimer_module, "V3_FOR_HAND_DRAWN", False)
    with pytest.raises(ValueError, match="TensorFlow only"):
        predict_SMILES(IMAGE, hand_drawn=True, backend="torch")
    assert fakes.loads == []


def test_backend_is_keyword_only():
    with pytest.raises(TypeError):
        predict_SMILES(IMAGE, False, False, "torch")


def test_without_torch_nothing_is_downloaded(monkeypatch):
    calls = []
    monkeypatch.setattr(decimer_module.runtime, "ensure_model", lambda spec, *a, **k: calls.append(spec))
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch now raises ImportError
    with pytest.raises(ImportError, match=r"pip install decimer\[torch\]"):
        decimer_module._load_v3_model("DECIMER_3_TORCH")
    assert calls == []


def test_importing_decimer_does_not_import_torch():
    script = ("import sys\nimport DECIMER, DECIMER.decimer, DECIMER.v3.torch_model, DECIMER.v3.pipeline\n"
              "print('TORCH', 'torch' in sys.modules)\n")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "TORCH False" in result.stdout


def test_torch_model_specs():
    for spec in (decimer_module.V3_TORCH_MODEL_SPEC, decimer_module.V3_NC_TORCH_MODEL_SPEC):
        assert spec.files == ("model.safetensors", "decimer3.json")
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0
        assert spec.url == "" or spec.url.startswith("https://")
    assert decimer_module.V3_TORCH_MODEL_SPEC.folder == "decimer_v3_torch"
    assert decimer_module.V3_NC_TORCH_MODEL_SPEC.folder == "decimer_v3_nc_torch"


# ---------------------------------------------------------------------------
# Checkpoint conversion (numpy only)
# ---------------------------------------------------------------------------
def test_flax_to_torch_layouts():
    rng = np.random.default_rng(0)
    conv = rng.normal(size=(3, 3, 2, 4)).astype(np.float32)
    dense = rng.normal(size=(5, 7)).astype(np.float32)
    query = rng.normal(size=(6, 2, 3)).astype(np.float32)
    qbias = rng.normal(size=(2, 3)).astype(np.float32)
    out = rng.normal(size=(2, 3, 6)).astype(np.float32)
    flat = {"img/cnn/stem/kernel": conv, "img/stem_proj/kernel": dense, "img/stem_proj/bias": dense[0],
            "blk/query/kernel": query, "blk/query/bias": qbias, "blk/out/kernel": out,
            "blk/q_norm/scale": qbias[0], "dec/embed/embedding": dense, "img/pos_embedding": conv[0],
            "blk/ls1": dense[1]}
    got = tm.flax_to_torch(flat)
    assert sorted(got) == sorted(["img.cnn.stem.weight", "img.stem_proj.weight", "img.stem_proj.bias",
                                  "blk.query.weight", "blk.query.bias", "blk.out.weight",
                                  "blk.q_norm.weight", "dec.embed.weight", "img.pos_embedding", "blk.ls1"])
    w = got["img.cnn.stem.weight"]
    assert w.shape == (4, 2, 3, 3) and w[3, 1, 2, 0] == conv[2, 0, 1, 3]
    assert np.array_equal(got["img.stem_proj.weight"], dense.T)
    q = got["blk.query.weight"]  # torch Linear: x @ q.T == einsum("i,ihd->hd")
    x = rng.normal(size=6).astype(np.float32)
    np.testing.assert_allclose(q @ x, np.einsum("i,ihd->hd", x, query).reshape(-1), rtol=1e-5, atol=1e-6)
    assert np.array_equal(got["blk.query.bias"], qbias.reshape(-1))
    y = rng.normal(size=(2, 3)).astype(np.float32)
    np.testing.assert_allclose(got["blk.out.weight"] @ y.reshape(-1), np.einsum("hd,hdo->o", y, out),
                               rtol=1e-5, atol=1e-6)
    assert np.array_equal(got["dec.embed.weight"], dense)  # embedding: same layout
    assert np.array_equal(got["img.pos_embedding"], conv[0])
    assert all(v.dtype == np.float32 and v.flags.c_contiguous for v in got.values())


# ---------------------------------------------------------------------------
# The network (needs torch)
# ---------------------------------------------------------------------------
TINY_ARCH = {
    "format": tm.ARCH_FORMAT, "image_size": 64, "stem_channels": 8, "group_size": 8,
    "cnn_stages": [["fused", 1, 1, 8, 1], ["fused", 2, 2, 16, 2], ["fused", 2, 2, 16, 1],
                   ["mb", 2, 2, 24, 2], ["mb", 2, 1, 32, 1]],
    "enc_width": 32, "enc_depth": 2, "enc_heads": 2, "enc_mlp_dim": 48, "enc_qk_norm": True, "registers": 2,
    "rope2d_base": 100.0, "dec_width": 32, "dec_depth": 2, "dec_heads": 2, "dec_mlp_dim": 40,
    "dec_qk_norm": True, "rope_base": 10000.0, "vocab_padded": 16, "max_len": 12,
}
TINY_TOKENS = ["<pad>", "<start>", "<end>", "<cxsmi>", "</cxsmi>", "C", "O", "N", "(", ")", "=", "1", "<b0>", "<b1>"]


def tiny_folder(path: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(0)
    net = tm.build_network(TINY_ARCH)
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0.0, 0.3)
    path.mkdir(parents=True, exist_ok=True)
    save_file(net.state_dict(), str(path / tm.WEIGHTS_FILE),
              metadata={tm.ARCH_METADATA: json.dumps(TINY_ARCH)})
    config = {"tokens": TINY_TOKENS, "pad_id": 0, "start_id": 1, "end_id": 2, "coord_block_first_id": 12,
              "max_decode_steps": 10, "image_size": 64, "postprocess": []}
    (path / "decimer3.json").write_text(json.dumps(config))
    return path


@needs_torch
def test_tiny_model_folder_loads_and_decodes(tmp_path):
    model = tm.V3TorchModel(tiny_folder(tmp_path / "m"), threads=1)
    x = np.random.default_rng(1).uniform(-1, 1, (64, 64, 3)).astype(np.float32)
    ids = model.decode_ids(x)
    assert 1 <= len(ids) <= 10 and ids.dtype == np.int32
    assert all(0 <= i < len(TINY_TOKENS) for i in ids)  # never a padded id
    assert np.array_equal(ids, model.decode_ids(x[None]))
    text, cut_off = model.predict_text(x)
    assert isinstance(text, str) and cut_off == (int(ids[-1]) != 2)
    assert model.step0_logits(x).shape == (16,)
    reading = model.read(x)  # the second look reads with this
    assert (reading.text, reading.cut_off) == (text, cut_off)
    assert 0 < reading.least_sure <= 1 and reading.mean_logp <= 0


@needs_torch
def test_the_cached_step_equals_a_full_causal_forward(tmp_path):
    """Each KV-cache step gives the logits of a full forward pass over the prefix."""
    import torch
    import torch.nn.functional as F

    from DECIMER.v3._torch_net import rope

    model = tm.V3TorchModel(tiny_folder(tmp_path / "m"), threads=1, device="cpu")
    net, dec = model.net, model.net.dec
    x = torch.from_numpy(np.random.default_rng(2).uniform(-1, 1, (1, 3, 64, 64)).astype(np.float32))
    tokens = [1, 5, 7, 5, 6, 9, 10, 5]
    with torch.inference_mode():
        memory = net.img(x)
        caches = dec.init_cache(memory, 10)
        stepped = torch.stack([dec.step(torch.tensor([t]), p, caches)[0] for p, t in enumerate(tokens)])
        mem = dec.mem_proj(memory)
        h = dec.embed(torch.tensor(tokens))[None]
        n = len(tokens)
        cos, sin = dec.rope_cos[:n], dec.rope_sin[:n]
        for layer in dec.layers():
            y = layer.norm_sa(h)
            k, v = layer.self_attn.kv(y)
            q = rope(layer.self_attn.q(y), cos, sin)
            o = F.scaled_dot_product_attention(q.transpose(1, 2), rope(k, cos, sin).transpose(1, 2),
                                               v.transpose(1, 2), is_causal=True)
            h = h + layer.self_attn.out(o.transpose(1, 2).reshape(1, n, -1))
            ck, cv = layer.cross_attn.kv(mem)
            o = F.scaled_dot_product_attention(layer.cross_attn.q(layer.norm_ca(h)).transpose(1, 2),
                                               ck.transpose(1, 2), cv.transpose(1, 2))
            h = h + layer.cross_attn.out(o.transpose(1, 2).reshape(1, n, -1))
            h = h + layer.mlp(layer.norm_mlp(h))
        full = dec.final_norm(h)[0] @ dec.embed.weight.T
    np.testing.assert_allclose(stepped.numpy(), full.numpy(), rtol=1e-4, atol=1e-4)


@needs_torch
def test_conv_same_padding_at_stride_2_pads_bottom_and_right():
    import torch

    from DECIMER.v3._torch_net import Conv

    conv = Conv(1, 1, 3, 2)
    with torch.no_grad():
        conv.weight.fill_(1.0)
        x = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
        y = conv(x)[0, 0].numpy()
    a = x[0, 0].numpy()
    want = [[a[0:3, 0:3].sum(), a[0:3, 2:4].sum()], [a[2:4, 0:3].sum(), a[2:4, 2:4].sum()]]
    assert np.array_equal(y, np.array(want, np.float32))


@needs_torch
def test_group_norm_is_accurate_on_a_white_background():
    """A large mean with a small spread (white background): the one-pass variance
    E[x^2] - E[x]^2 is several % off in float32 here; two-pass is not."""
    import torch

    from DECIMER.v3._torch_net import GroupNorm

    rng = np.random.default_rng(3)
    x = (1.0 + 1e-3 * rng.normal(size=(1, 8, 256, 256))).astype(np.float32)
    with torch.no_grad():
        y = GroupNorm(8)(torch.from_numpy(x)).numpy()
    x64 = x.astype(np.float64)
    want = (x64 - x64.mean()) / np.sqrt(x64.var() + 1e-6)
    assert np.abs(y - want).max() < 1e-3


@needs_torch
def test_a_folder_without_the_architecture_is_refused(tmp_path):
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(2)}, str(tmp_path / tm.WEIGHTS_FILE))
    with pytest.raises(ValueError, match="decimer3_arch"):
        tm.read_arch(tmp_path / tm.WEIGHTS_FILE)


# ---------------------------------------------------------------------------
# Real models (DECIMER_MODEL_DIR or the download)
# ---------------------------------------------------------------------------
@pytest.mark.model
@needs_torch
@pytest.mark.parametrize("model", ["v3", "v3-nc"])
def test_torch_backend_reads_caffeine(model):
    assert predict_SMILES(IMAGE, model=model, backend="torch") == CAFFEINE


@pytest.mark.model
@needs_torch
@pytest.mark.parametrize("name", ["DECIMER_3", "DECIMER_3_NC"])
def test_torch_and_onnx_give_the_same_token_ids(name):
    from DECIMER.v3 import prep

    onnx_model = decimer_module._lazy(name)
    torch_model = decimer_module._lazy(name + "_TORCH")
    images = sorted((REPO_ROOT / "tests" / "parity" / "images").glob("*.png"))[:6]
    for path in images:
        x = prep.to_model_input(prep.trim_image(str(path)))
        assert np.array_equal(onnx_model.decode_ids(x), torch_model.decode_ids(x)), path.name


@needs_torch
def test_device_choice(monkeypatch):
    import torch

    monkeypatch.delenv(tm.DEVICE_ENV, raising=False)
    auto = "cuda" if torch.cuda.is_available() else "cpu"
    assert tm.resolve_device().type == auto
    assert tm.resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setenv(tm.DEVICE_ENV, " CPU ")
    assert tm.resolve_device() == torch.device("cpu")
    assert tm.resolve_device("auto").type == auto  # the argument wins over the variable
    with pytest.raises(ValueError, match="unknown torch device"):
        tm.resolve_device("gpu0")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            tm.resolve_device("cuda")


@needs_torch
def test_tiny_model_on_the_cpu_device(tmp_path, monkeypatch):
    monkeypatch.setenv(tm.DEVICE_ENV, "cpu")
    model = tm.V3TorchModel(tiny_folder(tmp_path / "m"), threads=1)
    assert model.device.type == "cpu"
    assert all(p.device.type == "cpu" for p in model.net.parameters())
