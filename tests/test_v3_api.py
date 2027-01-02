"""predict_SMILES and load_models with DECIMER 3 (fake model, offline)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import DECIMER.decimer as decimer_module
from DECIMER import load_models
from DECIMER import predict_SMILES

pytest.importorskip("rdkit")

from DECIMER.v3.model import Reading  # noqa: E402

IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")


class FakeV3:
    """Stands in for V3OnnxModel: returns fixed record texts and counts the calls."""

    max_steps = 512

    def __init__(self, texts=("<cxsmi>CO*<r>R1</r></cxsmi>",), cut_off=False, rules=()):
        self.texts = list(texts)
        self.cut_off = cut_off
        self.postprocess_rules = rules
        self.inputs = []

    def predict_text(self, model_input):
        self.inputs.append(model_input)
        text = self.texts[min(len(self.inputs), len(self.texts)) - 1]
        return text, self.cut_off

    def read(self, model_input):
        text, cut_off = self.predict_text(model_input)
        return Reading(text, cut_off, least_sure=0.9, mean_logp=-0.1)


class FakeV2:
    def __call__(self, image):
        return np.array([[1, 2, 3, 4]], np.int32), np.array([0.0, 0.9, 0.9, 0.9], np.float32)


@pytest.fixture
def models(monkeypatch):
    v3 = FakeV3()
    loads = []

    def load_v3():
        loads.append("DECIMER_3")
        return v3

    monkeypatch.setitem(decimer_module._lazy_loaders, "DECIMER_3", load_v3)
    v3_nc = FakeV3(texts=("<cxsmi>CCO</cxsmi>",))

    def load_v3_nc():
        loads.append("DECIMER_3_NC")
        return v3_nc

    monkeypatch.setitem(decimer_module._lazy_loaders, "DECIMER_3_NC", load_v3_nc)
    monkeypatch.setitem(vars(decimer_module), "tokenizer",
                        SimpleNamespace(index_word={1: "<start>", 2: "C", 3: "O", 4: "<end>"}))
    monkeypatch.setitem(vars(decimer_module), "DECIMER_V2", FakeV2())
    monkeypatch.setitem(vars(decimer_module), "DECIMER_Hand_drawn", FakeV2())
    for name in ("DECIMER_3", "DECIMER_3_NC"):
        vars(decimer_module).pop(name, None)
    yield SimpleNamespace(v3=v3, v3_nc=v3_nc, loads=loads)
    for name in ("DECIMER_3", "DECIMER_3_NC"):
        vars(decimer_module).pop(name, None)


def test_default_is_decimer_3_plain_smiles(models):
    assert predict_SMILES(IMAGE) == "CO*"
    assert models.loads == ["DECIMER_3"]
    x = models.v3.inputs[0]
    assert x.shape == (512, 512, 3) and x.dtype == np.float32 and x.min() >= -1 and x.max() <= 1


def test_cxsmiles_output_keeps_the_labels(models):
    assert predict_SMILES(IMAGE, output="cxsmiles") == "CO* |$;;R1$|"


def test_v2_is_still_reachable(models):
    assert predict_SMILES(IMAGE, model="v2") == "CO"
    assert models.loads == []


def test_hand_drawn_uses_decimer_3_and_the_old_model_stays_reachable(models, monkeypatch):
    assert decimer_module.V3_FOR_HAND_DRAWN
    assert predict_SMILES(IMAGE, hand_drawn=True) == "CO*"
    assert predict_SMILES(IMAGE, hand_drawn=True, model="v2") == "CO"
    monkeypatch.setattr(decimer_module, "V3_FOR_HAND_DRAWN", False)
    assert predict_SMILES(IMAGE, hand_drawn=True) == "CO"


def test_confidence_uses_decimer_2_with_a_deprecation_warning(models):
    with pytest.warns(DeprecationWarning):
        smiles, tokens = predict_SMILES(IMAGE, confidence=True)
    assert smiles == "CO" and [t for t, _ in tokens] == ["C", "O"]
    with pytest.raises(ValueError):
        predict_SMILES(IMAGE, confidence=True, model="v3")


def test_bad_arguments(models):
    with pytest.raises(ValueError):
        predict_SMILES(IMAGE, model="v4")
    with pytest.raises(ValueError):
        predict_SMILES(IMAGE, output="inchi")


def test_cut_off_prediction_warns_and_still_returns_a_string(models):
    models.v3.texts = ["<cxsmi>CCCC(C"]  # no closing tag: the decode hit the limit
    models.v3.cut_off = True
    with pytest.warns(UserWarning, match="maximum output length"):
        assert predict_SMILES(IMAGE) == "CCCC(C"


@pytest.mark.parametrize("second_look", [True, False])
def test_hybrid_rule_c_runs_the_second_pass_only_when_needed(models, second_look):
    models.v3.postprocess_rules = ("hybrid_c",)
    models.v3.texts = ["<cxsmi>CC=CC</cxsmi>", "<cxsmi>C/C=C/C</cxsmi>"]
    assert predict_SMILES(IMAGE, second_look=second_look) == "C/C=C/C"
    assert len(models.v3.inputs) == 2  # trim, then the DECIMER 2 style pass
    models.v3.inputs.clear()
    models.v3.texts = ["<cxsmi>CCO</cxsmi>"]
    assert predict_SMILES(IMAGE, second_look=second_look) == "CCO"
    assert len(models.v3.inputs) == 1
    models.v3.inputs.clear()
    models.v3.texts = ["<cxsmi>CC=CC</cxsmi>", "<cxsmi>C/C=C/C</cxsmi>"]
    assert predict_SMILES(IMAGE, postprocess=False) == "CC=CC"
    assert len(models.v3.inputs) == 1


def test_p2_rule_expands_labels(models):
    models.v3.postprocess_rules = ("p2",)
    models.v3.texts = ["<cxsmi>c1ccccc1*<r>OMe</r></cxsmi>"]
    assert predict_SMILES(IMAGE) == "c1ccccc1O(C)"  # P2 writes the expansion as a branch


def test_a_bad_image_fails_before_the_model_loads(models, tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_SMILES(str(tmp_path / "missing.png"))
    assert models.loads == []


def test_load_models_loads_decimer_3_once(models):
    load_models()
    load_models()
    predict_SMILES(IMAGE)
    assert models.loads == ["DECIMER_3"]


def test_v3_nc_uses_the_non_commercial_model_only_when_asked_for(models):
    assert predict_SMILES(IMAGE) == "CO*"
    assert models.loads == ["DECIMER_3"]
    assert predict_SMILES(IMAGE, model="v3-nc") == "CCO"
    assert predict_SMILES(IMAGE, model="v3-nc", hand_drawn=True) == "CCO"
    assert models.loads == ["DECIMER_3", "DECIMER_3_NC"]


def test_v3_nc_gives_no_confidence_values(models):
    with pytest.raises(ValueError):
        predict_SMILES(IMAGE, confidence=True, model="v3-nc")
    assert models.loads == []
