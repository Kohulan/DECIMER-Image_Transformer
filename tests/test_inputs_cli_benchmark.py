"""Tests for image inputs, the command line and the benchmark scripts.

None of them needs the network or the real models.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import DECIMER.decimer as decimer_module
from DECIMER import pre_process

TESTS = Path(__file__).resolve().parent
REPO_ROOT = TESTS.parent
CAFFEINE = TESTS / "caffeine.png"


def check_model_input(tensor):
    assert tuple(tensor.shape) == (512, 512, 3)
    assert tensor.dtype == np.float32
    assert np.isfinite(np.asarray(tensor)).all()


def test_path_input():
    check_model_input(pre_process.decode_image(str(CAFFEINE)))


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_numpy_input_gives_the_same_tensor_as_the_file(mode):
    array = np.asarray(Image.open(CAFFEINE).convert(mode))
    from_array = pre_process.decode_image(array)
    check_model_input(from_array)
    if mode == "RGBA":
        from_file = pre_process.decode_image(str(CAFFEINE))
        assert np.array_equal(np.asarray(from_array), np.asarray(from_file))


def test_transparent_background_becomes_white(tmp_path):
    image = Image.open(CAFFEINE).convert("RGBA")
    pixels = np.asarray(image).copy()
    white = (pixels[..., :3] > 250).all(axis=-1)
    pixels[white, 3] = 0  # make the white background transparent
    transparent = tmp_path / "transparent.png"
    Image.fromarray(pixels).save(transparent)
    assert np.array_equal(
        np.asarray(pre_process.decode_image(str(transparent))),
        np.asarray(pre_process.decode_image(str(CAFFEINE))),
    )


def test_heif_input(tmp_path):
    from pillow_heif import register_heif_opener

    register_heif_opener()
    heic = tmp_path / "caffeine.heic"
    try:
        Image.open(CAFFEINE).convert("RGB").save(heic)
    except (KeyError, OSError, ValueError) as error:
        pytest.skip(f"this pillow-heif cannot write HEIF files: {error}")
    check_model_input(pre_process.decode_image(str(heic)))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
class FakeV3:
    """Stands in for DECIMER 3: always the record of methanol."""

    max_steps = 512
    postprocess_rules = ()

    def predict_text(self, model_input):
        return "<cxsmi>CO</cxsmi>", False


class FakeModel:
    def __call__(self, image):
        return np.array([[1, 2, 3, 4]], np.int32), np.array([0.0, 0.9, 0.9, 0.9], np.float32)


@pytest.fixture
def fake_models(monkeypatch):
    tokenizer = SimpleNamespace(index_word={1: "<start>", 2: "C", 3: "O", 4: "<end>"})
    # setitem on the module dict: getattr() would load the real model first
    monkeypatch.setitem(vars(decimer_module), "tokenizer", tokenizer)
    monkeypatch.setitem(vars(decimer_module), "DECIMER_V2", FakeModel())
    monkeypatch.setitem(vars(decimer_module), "DECIMER_3", FakeV3())


def test_cli_prints_the_smiles(fake_models, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["decimer", str(CAFFEINE)])
    decimer_module.main()
    assert capsys.readouterr().out.strip() == "CO"


def test_cli_options_go_to_predict_smiles(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(decimer_module, "predict_SMILES",
                        lambda image, **options: calls.append((image, options)) or "C")
    monkeypatch.setattr(sys, "argv", ["decimer", "x.png", "--hand-drawn", "--model", "v2",
                                      "--output", "cxsmiles", "--no-postprocess"])
    decimer_module.main()
    assert calls == [("x.png", dict(hand_drawn=True, model="v2", output="cxsmiles",
                                    postprocess=False, backend="onnx", second_look=True))]
    monkeypatch.setattr(sys, "argv", ["decimer", "x.png"])
    decimer_module.main()
    assert calls[1] == ("x.png", dict(hand_drawn=False, model="auto", output="smiles",
                                      postprocess=True, backend="onnx", second_look=True))
    monkeypatch.setattr(sys, "argv", ["decimer", "x.png", "--backend", "torch"])
    decimer_module.main()
    assert calls[2] == ("x.png", dict(hand_drawn=False, model="auto", output="smiles",
                                      postprocess=True, backend="torch", second_look=True))
    assert capsys.readouterr().out.split() == ["C", "C", "C"]


def test_cli_rejects_an_unknown_model(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["decimer", "x.png", "--model", "v9"])
    with pytest.raises(SystemExit):
        decimer_module.main()


def test_cli_without_an_image_prints_the_usage(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["decimer"])
    decimer_module.main()
    assert "Usage" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Benchmark scripts
# ---------------------------------------------------------------------------
def load_script(name):
    path = REPO_ROOT / "Benchmark" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_run_resumes_without_duplicates(tmp_path, monkeypatch):
    run = load_script("run_decimer_save_results")
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.png", "b.png"):
        (images / name).write_bytes(b"")
    calls = []
    monkeypatch.setattr(run, "predict_SMILES", lambda path: calls.append(path) or "C")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bench.txt").write_text("a.png\tCC\n")
    monkeypatch.setattr(sys, "argv", ["run", str(images), "bench"])

    run.main()

    assert [Path(path).name for path in calls] == ["b.png"]
    lines = (tmp_path / "bench.txt").read_text().splitlines()
    assert sorted(lines) == ["a.png\tCC", "b.png\tC"]


def test_benchmark_evaluation_skips_a_missing_reference(tmp_path, capsys):
    pytest.importorskip("rdkit")
    evaluate = load_script("evaluate_benchmarks")
    references = tmp_path / "references"
    references.mkdir()
    from rdkit import Chem

    Chem.MolToMolFile(Chem.MolFromSmiles("CCO"), str(references / "first.mol"))
    results = tmp_path / "results.txt"
    # "second" has no reference file: it must not be compared with "first".
    results.write_text("first.png\tCCO\nsecond.png\tCCO\n")

    evaluate.compare_molecules_inchi_match(str(results), str(references))

    out = capsys.readouterr().out
    assert "No reference file found for second.png" in out
    assert "1 out of 2 (50.0%)" in out
