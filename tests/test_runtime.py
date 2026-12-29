"""DECIMER.runtime: model download checks and ONNX Runtime sessions (offline)."""
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pytest

from DECIMER import runtime


def _tiny_onnx(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
    graph = helper.make_graph([helper.make_node("Add", ["x", "x"], ["y"])], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


@pytest.fixture
def model_zip(tmp_path):
    source = tmp_path / "src" / "tiny_model"
    source.mkdir(parents=True)
    _tiny_onnx(source / "model.onnx")
    zip_path = tmp_path / "tiny_model.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(source / "model.onnx", "tiny_model/model.onnx")
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    spec = runtime.ModelSpec("tiny_model", "https://example.org/tiny.zip", digest, ("model.onnx",))
    return spec, zip_path


@pytest.fixture
def fake_pystow(tmp_path, monkeypatch, model_zip):
    """pystow with no network: ensure() writes the good zip, or the next queued
    damaged payload. Returns (list of force flags per call, payload queue)."""
    _, good_zip = model_zip
    home = tmp_path / "pystow"
    calls = []
    payloads = []

    def ensure(module, url, name, force=False):
        calls.append(force)
        target = home / module / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or force:
            payload = payloads.pop(0) if payloads else None
            target.write_bytes(payload if payload is not None else good_zip.read_bytes())
        return target

    monkeypatch.setattr(runtime.pystow, "ensure", ensure)
    monkeypatch.setattr(runtime.pystow, "join",
                        lambda module, ensure_exists=False: home / module)
    monkeypatch.delenv("DECIMER_MODEL_DIR", raising=False)
    return calls, payloads


def test_ensure_model_downloads_once(model_zip, fake_pystow):
    spec, _ = model_zip
    calls, _ = fake_pystow
    folder = runtime.ensure_model(spec, verbose=False)
    assert (folder / "model.onnx").is_file()
    assert not (folder.parent / "tiny_model.zip").exists()
    assert runtime.ensure_model(spec, verbose=False) == folder
    assert calls == [False]


def test_damaged_download_is_fetched_again(model_zip, fake_pystow):
    spec, _ = model_zip
    calls, payloads = fake_pystow
    payloads.append(b"partial")
    folder = runtime.ensure_model(spec, verbose=False)
    assert (folder / "model.onnx").is_file()
    assert calls == [False, True]


def test_wrong_checksum_twice_raises(model_zip, fake_pystow):
    spec, _ = model_zip
    fake_pystow[1].extend([b"bad", b"bad again"])
    with pytest.raises(OSError, match="SHA-256"):
        runtime.ensure_model(spec, verbose=False)


def test_new_checksum_downloads_again(model_zip, fake_pystow):
    spec, _ = model_zip
    runtime.ensure_model(spec, verbose=False)
    # Same file, but the registry now names a different source: refresh.
    marker = runtime.model_dir(spec) / runtime._MARKER
    marker.write_text("old source\n")
    runtime.ensure_model(spec, verbose=False)
    assert len(fake_pystow[0]) == 2


def test_complete_folder_without_marker_is_used_offline(model_zip, fake_pystow):
    """Models copied in by hand (no marker file) are used without any download."""
    spec, _ = model_zip
    folder = runtime.model_dir(spec)
    folder.mkdir(parents=True)
    _tiny_onnx(folder / "model.onnx")
    assert runtime.ensure_model(spec, verbose=False) == folder
    assert fake_pystow[0] == []
    assert (folder / "model.onnx").is_file()


def test_failed_refresh_keeps_the_old_folder(model_zip, fake_pystow):
    """A new model version that cannot be downloaded leaves the old files in place."""
    spec, _ = model_zip
    folder = runtime.ensure_model(spec, verbose=False)
    (folder / runtime._MARKER).write_text("old source\n")
    fake_pystow[1].extend([b"bad", b"bad again"])
    with pytest.raises(OSError, match="SHA-256"):
        runtime.ensure_model(spec, verbose=False)
    assert (folder / "model.onnx").is_file()


def test_model_dir_override_never_downloads(tmp_path, monkeypatch, model_zip):
    spec, _ = model_zip
    monkeypatch.setenv("DECIMER_MODEL_DIR", str(tmp_path / "models"))
    with pytest.raises(FileNotFoundError):
        runtime.ensure_model(spec, verbose=False)
    (tmp_path / "models" / "tiny_model").mkdir(parents=True)
    _tiny_onnx(tmp_path / "models" / "tiny_model" / "model.onnx")
    assert runtime.ensure_model(spec, verbose=False) == tmp_path / "models" / "tiny_model"


def test_num_threads(monkeypatch):
    monkeypatch.delenv("DECIMER_NUM_THREADS", raising=False)
    assert 1 <= runtime.num_threads() <= runtime.DEFAULT_NUM_THREADS
    monkeypatch.setenv("DECIMER_NUM_THREADS", "2")
    assert runtime.num_threads() == 2
    assert runtime.num_threads(3) == 3
    with pytest.raises(ValueError):
        runtime.num_threads(0)


def test_create_session_runs_a_model(tmp_path):
    pytest.importorskip("onnxruntime")
    _tiny_onnx(tmp_path / "model.onnx")
    session = runtime.create_session(tmp_path / "model.onnx", threads=1)
    (out,) = session.run(None, {"x": np.array([1.0, 2.5], dtype=np.float32)})
    assert out.tolist() == [2.0, 5.0]


def test_unpublished_model_needs_its_files(model_zip, fake_pystow):
    """An empty URL: a complete folder is used, a missing or partial one is a clear error."""
    from dataclasses import replace

    spec = replace(model_zip[0], url="")
    with pytest.raises(RuntimeError, match="not published yet"):
        runtime.ensure_model(spec, verbose=False)
    assert fake_pystow[0] == []
    folder = runtime.model_dir(spec)
    folder.mkdir(parents=True)
    _tiny_onnx(folder / "model.onnx")
    assert runtime.ensure_model(spec, verbose=False) == folder
