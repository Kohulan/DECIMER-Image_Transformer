"""The v2 ONNX model wrapper, its decode loop and the tokenizer stand-in (offline)."""
import os
import pickle
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from DECIMER import v2_onnx
from DECIMER.decimer import load_tokenizer
from DECIMER.tokenizer import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_WORD = {0: "<pad>", 1: "<unk>", 2: "C", 3: "O", 13: "<start>", 14: "<end>"}


# ---------------------------------------------------------------------------
# Outputs keep the .numpy() of the tf.Tensor outputs of decimer 2.x
# ---------------------------------------------------------------------------
def test_tensor_like_outputs_support_the_old_tensor_calls():
    ids = v2_onnx._tensor_like(np.array([[13, 2, 3, 14]], np.int32))
    conf = v2_onnx._tensor_like(np.array([0.0, 0.9, 0.8, 0.7], np.float32))
    assert ids[0].numpy().tolist() == [13, 2, 3, 14]
    assert ids[0, -1].numpy() == 14
    assert ids.shape[-1] == 4
    assert len(conf) == 4 and conf[1].numpy() == np.float32(0.9)
    assert isinstance(np.asarray(ids), np.ndarray)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def test_tokenizer_json_round_trip(tmp_path):
    tok = Tokenizer(INDEX_WORD, num_words=1000, oov_token="<unk>")
    tok.to_json(tmp_path / "tokenizer.json")
    again = load_tokenizer(str(tmp_path / "tokenizer.json"))
    assert again.index_word == INDEX_WORD
    assert again.word_index["<end>"] == 14
    assert again.texts_to_sequences(["C O Xe"]) == [[2, 3, 1]]
    assert again.sequences_to_texts([[13, 2, 3, 14]]) == ["<start> C O <end>"]


def _pickle_like_keras(path):
    """Pickle an object whose class sits in a module named like Keras'
    *.preprocessing.text (a fake package, so that real Keras is never imported)."""
    names = ["decimer_test_keras", "decimer_test_keras.preprocessing",
             "decimer_test_keras.preprocessing.text"]
    for name in names:
        sys.modules[name] = types.ModuleType(name)
    module = sys.modules[names[-1]]

    class Tokenizer:  # noqa: D401 - stands in for the Keras class
        pass

    Tokenizer.__module__ = module.__name__
    Tokenizer.__qualname__ = "Tokenizer"
    module.Tokenizer = Tokenizer
    try:
        obj = Tokenizer()
        obj.index_word = dict(INDEX_WORD)
        obj.word_index = {v: k for k, v in INDEX_WORD.items()}
        obj.num_words, obj.oov_token, obj.split = 1000, "<unk>", " "
        obj.lower, obj.char_level, obj.filters = False, False, ""
        path.write_bytes(pickle.dumps(obj, protocol=4))
    finally:
        for name in names:
            del sys.modules[name]


def test_old_pickled_tokenizer_loads_without_keras(tmp_path):
    _pickle_like_keras(tmp_path / "tokenizer_SMILES.pkl")
    tok = load_tokenizer(str(tmp_path / "tokenizer_SMILES.pkl"))
    assert isinstance(tok, Tokenizer)
    assert tok.index_word[14] == "<end>"
    assert tok.texts_to_sequences(["C O"]) == [[2, 3]]


def test_pickled_tokenizer_refuses_other_classes(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(os.getcwd.__self__.getcwd))  # a module function
    with pytest.raises(pickle.UnpicklingError):
        load_tokenizer(str(path))


# ---------------------------------------------------------------------------
# Decode loop, with fake ONNX sessions
# ---------------------------------------------------------------------------
class FakeStep:
    """Returns the next token of a script as the most probable one, and records
    the inputs of every call."""

    def __init__(self, script, vocab=16):
        self.script = list(script)
        self.vocab = vocab
        self.calls = []

    def run(self, _, feeds):
        self.calls.append({k: np.array(v) for k, v in feeds.items()})
        t = int(feeds["pos"][0])
        probs = np.full((1, self.vocab), 0.01, np.float32)
        token = self.script[t] if t < len(self.script) else 2
        probs[0, token] = 0.5
        new = np.full((6, 1, 8, 1, 64), t, np.float32)
        return np.log(probs), probs, new, new.copy()


def fake_model(script):
    model = v2_onnx.V2OnnxModel.__new__(v2_onnx.V2OnnxModel)
    model.tokenizer = Tokenizer(INDEX_WORD)
    model.start_id, model.end_id, model.pad_id = 13, 14, 0
    model._init = types.SimpleNamespace(
        run=lambda _, feeds: [np.zeros((6, 1, 8, 256, 64), np.float32)] * 2)
    model._step = FakeStep(script)
    return model


def test_decode_stops_after_the_end_token():
    model = fake_model([2, 3, 14, 2])
    ids, conf = model.decode(np.zeros((1, 256, 512), np.float32))
    assert ids.tolist() == [[13, 2, 3, 14]]
    assert conf.dtype == np.float32 and conf.tolist() == [0.0, 0.5, 0.5, 0.5]
    calls = model._step.calls
    assert [int(c["token"][0, 0]) for c in calls] == [13, 2, 3]
    assert [c["past_k"].shape[3] for c in calls] == [0, 1, 2]
    assert calls[2]["past_k"][0, 0, 0, :, 0].tolist() == [0.0, 1.0]  # cache rows written


def test_decode_stops_at_the_maximum_length_without_an_end_token():
    model = fake_model([])
    ids, conf = model.decode(np.zeros((1, 256, 512), np.float32))
    assert ids.shape == (1, v2_onnx.MAX_LENGTH + 1)
    assert conf.shape == (v2_onnx.MAX_LENGTH + 1,)
    assert ids[0, -1] != 14


def test_decode_masks_pad_tokens_that_were_fed_back():
    model = fake_model([0, 2, 14])
    model.decode(np.zeros((1, 256, 512), np.float32))
    masks = [c["pad_mask"][0, 0, 0].tolist() for c in model._step.calls]
    assert masks == [[0.0], [0.0, 1.0], [0.0, 1.0, 0.0]]


# ---------------------------------------------------------------------------
# Real models (DECIMER_MODEL_DIR or the download)
# ---------------------------------------------------------------------------
@pytest.mark.model
def test_a_real_prediction_does_not_import_tensorflow(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    script = (
        "import sys\nfrom DECIMER import predict_SMILES\n"
        f"print(predict_SMILES({str(REPO_ROOT / 'tests' / 'caffeine.png')!r}))\n"
        f"print(predict_SMILES({str(REPO_ROOT / 'tests' / 'caffeine.png')!r}, hand_drawn=True))\n"
        "print('TENSORFLOW', 'tensorflow' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr[-3000:]
    lines = result.stdout.split("\n")
    assert lines[0] == lines[1] == "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    assert "TENSORFLOW False" in result.stdout
