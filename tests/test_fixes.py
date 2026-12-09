"""Tests for the phase 1 fixes. None of them needs the network or the real models."""
import importlib.util
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import DECIMER
import DECIMER.decimer as decimer_module
import DECIMER.utils as utils
from DECIMER import predict_SMILES

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")


def run_python(script, **env_changes):
    env = {k: v for k, v in os.environ.items() if k not in env_changes}
    env.update({k: v for k, v in env_changes.items() if v is not None})
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


IMPORT_REPORT = """
import os, sys
import DECIMER
print("CUDA", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("TFLOG", os.environ.get("TF_CPP_MIN_LOG_LEVEL"))
print("EFFICIENTNET", "efficientnet" in sys.modules)
print("TENSORFLOW", "tensorflow" in sys.modules)
print("ONNXRUNTIME", "onnxruntime" in sys.modules)
"""


def test_import_keeps_the_users_environment_variables():
    out = run_python(IMPORT_REPORT, CUDA_VISIBLE_DEVICES="5", TF_CPP_MIN_LOG_LEVEL="1")
    assert "CUDA 5" in out
    assert "TFLOG 1" in out


def test_import_sets_no_environment_variables():
    """decimer 2.x set CUDA_VISIBLE_DEVICES and TF_CPP_MIN_LOG_LEVEL for TensorFlow;
    decimer 3 has no TensorFlow and leaves the environment alone."""
    out = run_python(IMPORT_REPORT, CUDA_VISIBLE_DEVICES=None, TF_CPP_MIN_LOG_LEVEL=None)
    assert "CUDA None" in out
    assert "TFLOG None" in out


def test_import_does_not_need_the_efficientnet_package():
    out = run_python(IMPORT_REPORT)
    assert "EFFICIENTNET False" in out


def test_import_loads_neither_tensorflow_nor_onnxruntime():
    out = run_python(IMPORT_REPORT)
    assert "TENSORFLOW False" in out
    assert "ONNXRUNTIME False" in out


def test_model_definition_modules_import_from_training():
    """The v2 model code (moved to training/decimer_v2_model) imports on Keras 3."""
    if importlib.util.find_spec("tensorflow") is None:
        pytest.skip("TensorFlow is not installed (needed only for training)")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "training"), str(REPO_ROOT)])
    result = subprocess.run(
        [sys.executable, "-c",
         "import decimer_v2_model.config, decimer_v2_model.Efficient_Net_encoder, "
         "decimer_v2_model.Transformer_decoder\nprint('model-code-imports')\n"],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "model-code-imports" in result.stdout


def test_star_import_works():
    namespace = {}
    exec("from DECIMER import *", namespace)
    assert namespace["predict_SMILES"] is predict_SMILES
    assert namespace["load_models"] is DECIMER.load_models


def test_missing_image_raises_file_not_found_with_the_path(tmp_path):
    missing = str(tmp_path / "missing.png")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        predict_SMILES(missing)


def test_setup_version_matches_package_version_and_description_has_no_version():
    setup_text = (REPO_ROOT / "setup.py").read_text()
    version = re.search(r'version="([^"]+)"', setup_text).group(1)
    assert version == DECIMER.__version__
    description = re.search(r'description="([^"]+)"', setup_text).group(1)
    assert not re.search(r"\d+\.\d+\.\d+", description)


# ---------------------------------------------------------------------------
# Output that reaches the maximum length (GitHub issue #127)
# ---------------------------------------------------------------------------
INDEX_WORD = {1: "<start>", 2: "C", 3: "O", 4: "<end>"}


class TokensModel:
    def __init__(self, tokens):
        self.tokens = tokens

    def __call__(self, image):
        confidence = [0.0] + [0.5] * (len(self.tokens) - 1)
        return np.array([self.tokens], np.int32), np.array(confidence, np.float32)


@pytest.fixture
def fake_models(monkeypatch):
    tokenizer = SimpleNamespace(index_word=INDEX_WORD)
    # setitem on the module dict: getattr() would load the real model first
    monkeypatch.setitem(vars(decimer_module), "tokenizer", tokenizer)

    def use(tokens):
        monkeypatch.setitem(vars(decimer_module), "DECIMER_V2", TokensModel(tokens))

    return use


def test_complete_output_gives_no_warning(fake_models, recwarn):
    fake_models([1, 2, 3, 2, 4])
    with pytest.warns(DeprecationWarning):
        smiles, confidence = predict_SMILES(IMAGE, confidence=True)
    assert smiles == "COC"
    assert [token for token, _ in confidence] == ["C", "O", "C"]
    assert not [w for w in recwarn if "maximum" in str(w.message)]


def test_output_cut_at_the_maximum_length_warns(fake_models):
    fake_models([1, 2, 3, 2, 2])  # no <end> token: the model stopped at its limit
    with pytest.warns(UserWarning, match="maximum output length"):
        assert predict_SMILES(IMAGE, model="v2") == "COCC"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_output_cut_at_the_maximum_length_keeps_every_confidence_value(fake_models):
    fake_models([1, 2, 3, 2, 2])
    with pytest.warns(UserWarning):
        smiles, confidence = predict_SMILES(IMAGE, confidence=True)
    assert [token for token, _ in confidence] == ["C", "O", "C", "C"]


# ---------------------------------------------------------------------------
# A broken (half) download is fetched again
# ---------------------------------------------------------------------------
def make_zip(path, member="DECIMER_model/saved_model.pb"):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, b"placeholder")


def test_half_downloaded_zip_is_downloaded_again(tmp_path, monkeypatch):
    zip_path = tmp_path / "models.zip"
    zip_path.write_bytes(b"PK\x03\x04 this is only the first part")
    calls = []

    def fake_ensure(key, url, force=False):
        calls.append(force)
        if force:
            make_zip(zip_path)
        return zip_path

    monkeypatch.setattr(utils.pystow, "ensure", fake_ensure)
    utils.download_trained_weights("https://example.org/models.zip", tmp_path, verbose=0)

    assert calls == [False, True]
    assert (tmp_path / "DECIMER_model" / "saved_model.pb").exists()
    assert not zip_path.exists()


def test_a_good_zip_is_downloaded_once(tmp_path, monkeypatch):
    zip_path = tmp_path / "models.zip"
    calls = []

    def fake_ensure(key, url, force=False):
        calls.append(force)
        make_zip(zip_path)
        return zip_path

    monkeypatch.setattr(utils.pystow, "ensure", fake_ensure)
    utils.download_trained_weights("https://example.org/models.zip", tmp_path, verbose=0)
    assert calls == [False]
