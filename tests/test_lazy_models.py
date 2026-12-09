"""Tests for downloading and loading the models on first use instead of at import.

None of these tests needs the network or the real model files: pystow's download
and the ONNX model class are replaced by recorders, and the model files are tiny
placeholder files in a real zip, so the real download checks of DECIMER.runtime run.
"""
import dataclasses
import hashlib
import io
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import DECIMER.decimer as decimer_module
from DECIMER import load_models
from DECIMER import predict_SMILES
from DECIMER import runtime

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")
LAZY_NAMES = ("tokenizer", "DECIMER_V2", "DECIMER_Hand_drawn", "DECIMER_3")

PRINTED = decimer_module.V2_MODEL_SPECS["DECIMER"].folder
HAND_DRAWN = decimer_module.V2_MODEL_SPECS["DECIMER_HandDrawn"].folder
PRINTED_URL = f"https://example.org/{PRINTED}.zip"
HAND_DRAWN_URL = f"https://example.org/{HAND_DRAWN}.zip"


def model_zip_bytes(folder):
    """A zip that holds the placeholder files of one model folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in decimer_module.V2_MODEL_SPECS["DECIMER"].files:
            info = zipfile.ZipInfo(f"{folder}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, b"placeholder")
    return buffer.getvalue()


ZIPS = {PRINTED_URL: model_zip_bytes(PRINTED), HAND_DRAWN_URL: model_zip_bytes(HAND_DRAWN)}


def write_model_files(models_dir, folder):
    """Write the files (and the source marker) that count as an installed model."""
    url = f"https://example.org/{folder}.zip"
    directory = Path(models_dir) / folder
    directory.mkdir(parents=True, exist_ok=True)
    for name in decimer_module.V2_MODEL_SPECS["DECIMER"].files:
        (directory / name).write_bytes(b"placeholder")
    digest = hashlib.sha256(ZIPS[url]).hexdigest()
    (directory / runtime._MARKER).write_text(f"{url}\n{digest}\n")


class FakeModel:
    """Stands in for a loaded V2OnnxModel: <start> C O <end>, confidence 0.9 each."""

    def __init__(self, path):
        self.path = str(path)

    def __call__(self, image):
        return np.array([[1, 2, 3, 4]], np.int32), np.array([0.9] * 4, np.float32)


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    """An empty model directory, and recorders for everything that would download or load."""
    home = tmp_path / "pystow-home"
    monkeypatch.setenv("PYSTOW_HOME", str(home))
    monkeypatch.delenv("DECIMER_MODEL_DIR", raising=False)
    record = SimpleNamespace(
        home=home,
        models_dir=home / runtime.PYSTOW_MODULE,
        downloads=[],
        loads=[],
        tokenizer_paths=[],
        download_delay=0.0,
        download_error=None,
    )
    for key, url in (("DECIMER", PRINTED_URL), ("DECIMER_HandDrawn", HAND_DRAWN_URL)):
        spec = decimer_module.V2_MODEL_SPECS[key]
        monkeypatch.setitem(
            decimer_module.V2_MODEL_SPECS, key,
            dataclasses.replace(spec, url=url, sha256=hashlib.sha256(ZIPS[url]).hexdigest()),
        )

    def fake_ensure(module, url, name, force=False):
        record.downloads.append(url)
        time.sleep(record.download_delay)
        if record.download_error is not None:
            raise record.download_error
        target = runtime.pystow.join(module, ensure_exists=False) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(ZIPS[url])
        return target

    def fake_model(path, *args, **kwargs):
        record.loads.append(os.path.basename(str(path)))
        return FakeModel(path)

    def fake_load_tokenizer(path):
        record.tokenizer_paths.append(str(path))
        return SimpleNamespace(index_word={1: "<start>", 2: "C", 3: "O", 4: "<end>"})

    monkeypatch.setattr(runtime.pystow, "ensure", fake_ensure)
    monkeypatch.setattr(decimer_module, "V2OnnxModel", fake_model)
    monkeypatch.setattr(decimer_module, "load_tokenizer", fake_load_tokenizer)
    monkeypatch.setitem(decimer_module._lazy_loaders, "DECIMER_3",
                        lambda: record.loads.append("DECIMER_3"))

    def forget_loaded_models():
        for name in LAZY_NAMES:
            vars(decimer_module).pop(name, None)

    forget_loaded_models()
    yield record
    forget_loaded_models()


def test_import_does_no_network_and_loads_no_model(tmp_path):
    """`import DECIMER` in a fresh interpreter: no network, no model, no files."""
    home = tmp_path / "pystow-home"
    script = """
import os
import pathlib
import socket
import sys


def refuse(*args, **kwargs):
    raise AssertionError("network access while importing DECIMER")


socket.socket.connect = refuse
socket.create_connection = refuse
socket.getaddrinfo = refuse

import DECIMER
import DECIMER.decimer as decimer_module

for name in ("tokenizer", "DECIMER_V2", "DECIMER_Hand_drawn"):
    assert name not in vars(decimer_module), name
home = pathlib.Path(os.environ["PYSTOW_HOME"])
assert not (home / "DECIMER-V3").exists()
assert not list(home.rglob("*.onnx"))
assert "onnxruntime" not in sys.modules
print("import-is-passive")
"""
    env = dict(os.environ)
    env["PYSTOW_HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "import-is-passive" in result.stdout


def test_first_call_downloads_and_loads_once_second_call_reuses(recorded):
    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert recorded.downloads == [PRINTED_URL]
    assert recorded.loads == [PRINTED]
    assert len(recorded.tokenizer_paths) == 1

    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert recorded.downloads == [PRINTED_URL]
    assert recorded.loads == [PRINTED]
    assert len(recorded.tokenizer_paths) == 1


def test_hand_drawn_model_is_fetched_and_loaded_only_when_asked_for(recorded):
    predict_SMILES(IMAGE, model="v2")
    assert HAND_DRAWN_URL not in recorded.downloads
    assert HAND_DRAWN not in recorded.loads

    assert predict_SMILES(IMAGE, hand_drawn=True, model="v2") == "CO"
    assert recorded.downloads == [PRINTED_URL, HAND_DRAWN_URL]
    assert recorded.loads == [PRINTED, HAND_DRAWN]

    predict_SMILES(IMAGE, hand_drawn=True, model="v2")
    assert recorded.downloads == [PRINTED_URL, HAND_DRAWN_URL]
    assert recorded.loads == [PRINTED, HAND_DRAWN]


def test_hand_drawn_first_does_not_load_the_printed_model(recorded):
    """The tokenizer needs the printed model's files, but not the printed model itself."""
    predict_SMILES(IMAGE, hand_drawn=True, model="v2")
    assert recorded.loads == [HAND_DRAWN]
    assert PRINTED_URL in recorded.downloads


def test_confidence_output_is_unchanged(recorded):
    with pytest.warns(DeprecationWarning):
        smiles, tokens = predict_SMILES(IMAGE, confidence=True)
    assert smiles == "CO"
    assert [token for token, _ in tokens] == ["C", "O"]
    assert [float(value) for _, value in tokens] == pytest.approx([0.9, 0.9])


def test_prepopulated_model_directory_is_used_without_network(recorded):
    write_model_files(recorded.models_dir, PRINTED)
    write_model_files(recorded.models_dir, HAND_DRAWN)
    recorded.download_error = AssertionError("downloaded although the files exist")

    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert predict_SMILES(IMAGE, hand_drawn=True, model="v2") == "CO"

    assert recorded.downloads == []
    assert recorded.loads == [PRINTED, HAND_DRAWN]
    expected = os.path.join(recorded.models_dir, PRINTED, "tokenizer.json")
    assert recorded.tokenizer_paths == [expected]


def test_pystow_home_set_after_import_is_respected(recorded, tmp_path, monkeypatch):
    """The directory is looked up at first use, so a late PYSTOW_HOME still applies."""
    elsewhere = tmp_path / "baked-in-image"
    write_model_files(elsewhere / runtime.PYSTOW_MODULE, PRINTED)
    monkeypatch.setenv("PYSTOW_HOME", str(elsewhere))
    recorded.download_error = AssertionError("downloaded although the files exist")

    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert recorded.downloads == []
    assert not recorded.models_dir.exists()


def test_a_bad_image_fails_before_any_download(recorded, tmp_path):
    # decimer raises a bare Exception for an image it cannot read
    with pytest.raises(Exception):
        predict_SMILES(str(tmp_path / "missing.png"))
    assert recorded.downloads == []
    assert recorded.loads == []


def test_load_models_loads_the_printed_model_once(recorded):
    load_models(printed=False, v2=True)
    assert recorded.downloads == [PRINTED_URL]
    assert recorded.loads == [PRINTED]

    load_models(printed=False, v2=True)
    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert recorded.downloads == [PRINTED_URL]
    assert recorded.loads == [PRINTED]


def test_load_models_with_hand_drawn_loads_everything_decimer_2_8_0_loaded_at_import(
    recorded,
):
    load_models(printed=False, hand_drawn=True, v2=True)
    assert recorded.downloads == [PRINTED_URL, HAND_DRAWN_URL]
    assert sorted(recorded.loads) == sorted(["DECIMER_3", HAND_DRAWN, PRINTED])

    load_models(printed=False, hand_drawn=True, v2=True)
    assert len(recorded.loads) == 3


def test_load_models_without_the_printed_model(recorded):
    load_models(printed=False, hand_drawn=True)
    assert recorded.loads == ["DECIMER_3"]
    assert recorded.downloads == []


def test_load_models_hand_drawn_loads_the_old_model_if_decimer_3_is_not_used(
    recorded, monkeypatch
):
    monkeypatch.setattr(decimer_module, "V3_FOR_HAND_DRAWN", False)
    load_models(printed=False, hand_drawn=True)
    assert recorded.loads == [HAND_DRAWN]


def test_failed_download_is_not_cached_and_is_retried(recorded):
    recorded.download_error = OSError("zenodo is down")
    with pytest.raises(OSError, match="zenodo is down"):
        predict_SMILES(IMAGE, model="v2")
    assert recorded.loads == []

    recorded.download_error = None
    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert recorded.downloads == [PRINTED_URL, PRINTED_URL]
    assert recorded.loads == [PRINTED]


def test_concurrent_first_calls_download_and_load_once(recorded):
    recorded.download_delay = 0.3
    threads_count = 4
    barrier = threading.Barrier(threads_count)
    results = []
    errors = []

    def first_call():
        try:
            barrier.wait(timeout=30)
            results.append(predict_SMILES(IMAGE, model="v2"))
        except Exception as error:  # reported below, in the main thread
            errors.append(error)

    threads = [threading.Thread(target=first_call) for _ in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert errors == []
    assert results == ["CO"] * threads_count
    assert recorded.downloads == [PRINTED_URL]
    assert recorded.loads == [PRINTED]


def test_module_level_names_of_older_releases_still_resolve(recorded):
    """`from DECIMER.decimer import tokenizer, DECIMER_V2, ...` worked with decimer <= 2.8.0."""
    assert not hasattr(decimer_module, "no_such_name")
    assert recorded.loads == []

    from DECIMER.decimer import DECIMER_Hand_drawn
    from DECIMER.decimer import DECIMER_V2
    from DECIMER.decimer import tokenizer

    assert isinstance(DECIMER_V2, FakeModel)
    assert DECIMER_V2.path.endswith(PRINTED)
    assert isinstance(DECIMER_Hand_drawn, FakeModel)
    assert DECIMER_Hand_drawn.path.endswith(HAND_DRAWN)
    assert tokenizer.index_word[2] == "C"
    assert decimer_module.default_path == recorded.models_dir
    assert sorted(recorded.loads) == sorted([HAND_DRAWN, PRINTED])


def test_a_model_assigned_to_the_module_is_used(recorded):
    """Code that replaced decimer.DECIMER_V2 with its own model keeps working."""

    class OtherModel(FakeModel):
        def __call__(self, image):
            return np.array([[1, 3, 3, 4]]), np.array([0.5, 0.5, 0.5, 0.5], np.float32)

    decimer_module.DECIMER_V2 = OtherModel("my-own-model")
    assert predict_SMILES(IMAGE, model="v2") == "OO"
    assert recorded.loads == []
