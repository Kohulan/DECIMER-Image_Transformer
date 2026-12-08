"""Tests for the phase 1 fixes. None of them needs the network or the real models."""
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import tensorflow as tf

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
"""


def test_import_keeps_the_users_environment_variables():
    out = run_python(IMPORT_REPORT, CUDA_VISIBLE_DEVICES="5", TF_CPP_MIN_LOG_LEVEL="1")
    assert "CUDA 5" in out
    assert "TFLOG 1" in out


def test_import_keeps_the_old_defaults_when_nothing_is_set():
    out = run_python(IMPORT_REPORT, CUDA_VISIBLE_DEVICES=None, TF_CPP_MIN_LOG_LEVEL=None)
    assert "CUDA 0" in out
    assert "TFLOG 3" in out


def test_import_does_not_need_the_efficientnet_package():
    out = run_python(IMPORT_REPORT)
    assert "EFFICIENTNET False" in out


def test_import_does_not_start_the_tensorflow_runtime():
    """GPU settings (memory growth, devices) can only change before the runtime starts."""
    out = run_python(
        "import DECIMER, tensorflow as tf\n"
        "tf.config.threading.set_inter_op_parallelism_threads(3)\n"
        "print('runtime-not-started')\n"
    )
    assert "runtime-not-started" in out


def test_model_definition_modules_import():
    """DECIMER.config (in the docs) and the model code import on Keras 3 too."""
    out = run_python(
        "import DECIMER.config, DECIMER.Efficient_Net_encoder, "
        "DECIMER.Transformer_decoder\nprint('model-code-imports')\n"
    )
    assert "model-code-imports" in out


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
        return tf.constant([self.tokens]), tf.constant(confidence)


@pytest.fixture
def fake_models(monkeypatch):
    tokenizer = SimpleNamespace(index_word=INDEX_WORD)
    monkeypatch.setattr(decimer_module, "tokenizer", tokenizer, raising=False)

    def use(tokens):
        monkeypatch.setattr(
            decimer_module, "DECIMER_V2", TokensModel(tokens), raising=False
        )

    return use


def test_complete_output_gives_no_warning(fake_models, recwarn):
    fake_models([1, 2, 3, 2, 4])
    smiles, confidence = predict_SMILES(IMAGE, confidence=True)
    assert smiles == "COC"
    assert [token for token, _ in confidence] == ["C", "O", "C"]
    assert not [w for w in recwarn if "maximum" in str(w.message)]


def test_output_cut_at_the_maximum_length_warns(fake_models):
    fake_models([1, 2, 3, 2, 2])  # no <end> token: the model stopped at its limit
    with pytest.warns(UserWarning, match="maximum output length"):
        assert predict_SMILES(IMAGE) == "COCC"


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
