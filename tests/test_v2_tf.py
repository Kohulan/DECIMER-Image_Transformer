"""The optional TensorFlow backend of the DECIMER 2 models: predict_SMILES(..., backend="tf").

The offline tests need neither TensorFlow nor model files. The tests marked model run
the original SavedModels (DECIMER_MODEL_DIR/DECIMER_model and DECIMER_HandDrawn_model,
or the decimer 2.8.1 download) and are skipped without TensorFlow.
"""
import importlib.util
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
from DECIMER import v2_tf

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
HAVE_TF = importlib.util.find_spec("tensorflow") is not None
needs_tf = pytest.mark.skipif(not HAVE_TF, reason="needs tensorflow")
TF_NAMES = ("tokenizer_tf", "DECIMER_V2_TF", "DECIMER_Hand_drawn_TF")
ONNX_NAMES = ("tokenizer", "DECIMER_V2", "DECIMER_Hand_drawn")


class FakeV2:
    """Callable like the SavedModel: <start> C O <end>; records its calls."""

    def __init__(self, ids=(1, 2, 3, 4)):
        self.ids = list(ids)
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        n = len(self.ids)
        return np.array([self.ids], np.int32), np.array([0.0] + [0.75] * (n - 1), np.float32)


@pytest.fixture
def fakes(monkeypatch):
    loads = []
    models = {"DECIMER_V2_TF": FakeV2(), "DECIMER_Hand_drawn_TF": FakeV2((1, 3, 3, 4)),
              "DECIMER_V2": FakeV2((1, 2, 2, 4)), "DECIMER_Hand_drawn": FakeV2((1, 3, 2, 4))}
    tokenizer = SimpleNamespace(index_word={1: "<start>", 2: "C", 3: "O", 4: "<end>"})
    for name, obj in list(models.items()) + [("tokenizer_tf", tokenizer), ("tokenizer", tokenizer)]:
        monkeypatch.setitem(decimer_module._lazy_loaders, name,
                            lambda name=name, obj=obj: loads.append(name) or obj)
    for name in TF_NAMES + ONNX_NAMES:
        vars(decimer_module).pop(name, None)
    yield SimpleNamespace(loads=loads, models=models)
    for name in TF_NAMES + ONNX_NAMES:
        vars(decimer_module).pop(name, None)


def test_backend_tf_runs_the_tensorflow_models(fakes):
    assert predict_SMILES(IMAGE, model="v2", backend="tf") == "CO"
    assert predict_SMILES(IMAGE, model="v2", hand_drawn=True, backend="tf") == "OO"
    assert fakes.loads == ["tokenizer_tf", "DECIMER_V2_TF", "DECIMER_Hand_drawn_TF"]
    assert predict_SMILES(IMAGE, model="v2") == "CC"  # the ONNX models are separate
    assert "DECIMER_V2" in fakes.loads


def test_backend_tf_confidence(fakes):
    with pytest.warns(DeprecationWarning):
        smiles, tokens = predict_SMILES(IMAGE, confidence=True, backend="tf")
    assert smiles == "CO" and tokens == [("C", np.float32(0.75)), ("O", np.float32(0.75))]
    assert fakes.models["DECIMER_V2_TF"].calls == 1


def test_backend_tf_refuses_decimer_3(fakes, monkeypatch):
    for kwargs in ({}, {"model": "auto"}, {"model": "v3"}, {"model": "v3-nc"}, {"hand_drawn": True}):
        with pytest.raises(ValueError, match="model='v2'"):
            predict_SMILES(IMAGE, backend="tf", **kwargs)
    assert fakes.loads == []
    monkeypatch.setattr(decimer_module, "V3_FOR_HAND_DRAWN", False)  # "auto" hand-drawn is then v2
    assert predict_SMILES(IMAGE, hand_drawn=True, backend="tf") == "OO"


def test_load_models_with_the_tf_backend(fakes):
    load_models(backend="tf")
    assert fakes.loads == ["tokenizer_tf", "DECIMER_V2_TF"]
    load_models(printed=False, hand_drawn=True, backend="tf")
    assert fakes.loads == ["tokenizer_tf", "DECIMER_V2_TF", "DECIMER_Hand_drawn_TF"]


def test_cli_accepts_tf(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(decimer_module, "predict_SMILES",
                        lambda image, **options: calls.append(options) or "C")
    monkeypatch.setattr(sys, "argv", ["decimer", "x.png", "--model", "v2", "--backend", "tf"])
    decimer_module.main()
    assert calls[0]["backend"] == "tf" and calls[0]["model"] == "v2"


def test_without_tensorflow_nothing_is_downloaded(monkeypatch):
    calls = []
    monkeypatch.setattr(v2_tf.utils, "ensure_models", lambda *a, **k: calls.append(a) or {})
    monkeypatch.setitem(sys.modules, "tensorflow", None)  # import tensorflow now raises ImportError
    for name in ("DECIMER_V2_TF", "DECIMER_Hand_drawn_TF", "tokenizer_tf"):
        with pytest.raises(ImportError, match=r"pip install decimer\[tf\]"):
            decimer_module._lazy_loaders[name]()
    assert calls == []


def test_model_folder_uses_decimer_model_dir_without_download(tmp_path, monkeypatch):
    monkeypatch.setattr(v2_tf.utils, "ensure_models", lambda *a, **k: pytest.fail("download"))
    monkeypatch.setenv("DECIMER_MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="saved_model.pb"):
        v2_tf.model_folder("DECIMER", "https://example.org/models.zip")
    (tmp_path / "DECIMER_model").mkdir()
    (tmp_path / "DECIMER_model" / "saved_model.pb").write_bytes(b"x")
    assert v2_tf.model_folder("DECIMER", "https://example.org/models.zip") == tmp_path / "DECIMER_model"


def test_model_folder_downloads_where_decimer_2_8_1_did(tmp_path, monkeypatch):
    seen = {}

    def ensure_models(default_path, model_urls):
        seen.update(default_path=default_path, model_urls=model_urls)
        return {"DECIMER": os.path.join(default_path, "DECIMER_model")}

    monkeypatch.delenv("DECIMER_MODEL_DIR", raising=False)
    monkeypatch.setenv("PYSTOW_HOME", str(tmp_path))
    monkeypatch.setattr(v2_tf.utils, "ensure_models", ensure_models)
    url = decimer_module.model_urls["DECIMER"]
    assert v2_tf.model_folder("DECIMER", url) == tmp_path / "DECIMER-V2" / "DECIMER_model"
    assert seen == {"default_path": str(tmp_path / "DECIMER-V2"), "model_urls": {"DECIMER": url}}


def test_importing_decimer_does_not_import_tensorflow():
    script = ("import sys\nimport DECIMER, DECIMER.decimer, DECIMER.v2_tf\n"
              "print('TF', 'tensorflow' in sys.modules)\n")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "TF False" in result.stdout


# ---------------------------------------------------------------------------
# Real models (the SavedModels of decimer 2.x)
# ---------------------------------------------------------------------------
@pytest.mark.model
@needs_tf
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_tf_backend_reads_caffeine_like_onnx():
    assert predict_SMILES(IMAGE, model="v2", backend="tf") == CAFFEINE
    assert predict_SMILES(IMAGE, model="v2", hand_drawn=True, backend="tf") == CAFFEINE
    smiles, tf_conf = predict_SMILES(IMAGE, confidence=True, backend="tf")
    _, onnx_conf = predict_SMILES(IMAGE, confidence=True)
    assert smiles == CAFFEINE
    assert [t for t, _ in tf_conf] == [t for t, _ in onnx_conf]
    assert max(abs(float(a) - float(b)) for (_, a), (_, b) in zip(tf_conf, onnx_conf)) < 1e-4
    tf_words = decimer_module._lazy("tokenizer_tf").index_word
    assert tf_words == decimer_module._lazy("tokenizer").index_word
