import pickle
import sys
import threading
import warnings
from collections import OrderedDict
from collections import defaultdict
from pathlib import Path
from typing import List
from typing import Tuple
from typing import Union

import numpy as np

import DECIMER.pre_process as pre_process
import DECIMER.utils as utils
from DECIMER import runtime
from DECIMER.tokenizer import Tokenizer
from DECIMER.v2_onnx import V2OnnxModel

# The models are NOT downloaded or loaded when this module is imported. They are
# downloaded (if missing) and loaded the first time they are needed, either by the
# first predict_SMILES() call or by an explicit load_models(), and cached afterwards.
# They live in $PYSTOW_HOME/DECIMER-V3/ (PYSTOW_HOME defaults to ~/.data), read when
# the models are first needed. A directory that already holds them is used as it is,
# without any network access. DECIMER_MODEL_DIR points to model folders that are
# used as they are and never downloaded.
_V2_FILES = ("encoder.onnx", "decoder_init.onnx", "decoder_step.onnx", "tokenizer.json")

# The v2 models as ONNX files (exported with training/export_v2/export_onnx.py).
# The SHA-256 belongs to these exact zip files; a new export gives other bytes
# (same numbers), so a re-export needs a new checksum. An empty URL means the zip
# file is not published yet.
V2_MODEL_SPECS = {
    "DECIMER": runtime.ModelSpec(
        folder="decimer_v2_printed_onnx",
        url="",
        sha256="33169cc78f39976e8e57c044b0e5df429e502af95e6378adae49e673c6632534",
        files=_V2_FILES,
    ),
    "DECIMER_HandDrawn": runtime.ModelSpec(
        folder="decimer_v2_hand_drawn_onnx",
        url="",
        sha256="845faa32179669d43161cf34e11fc2cd71e4c4aa01462d2cab34abc47394870c",
        files=_V2_FILES,
    ),
}

# The TensorFlow SavedModels of decimer 2.x. decimer 3 does not use them; the names
# are kept for code that reads them.
model_urls = {
    "DECIMER": "https://zenodo.org/record/8300489/files/models.zip",
    "DECIMER_HandDrawn": "https://zenodo.org/records/10781330/files/DECIMER_HandDrawn_model.zip",
}


class _TokenizerUnpickler(pickle.Unpickler):
    """Reads the pickled Keras Tokenizer of decimer 2.x into the Tokenizer stand-in,
    without TensorFlow. Refuses every other class."""

    _ALLOWED = {
        ("collections", "OrderedDict"): OrderedDict,
        ("collections", "defaultdict"): defaultdict,
        ("builtins", "dict"): dict,
        ("builtins", "list"): list,
        ("builtins", "int"): int,
    }

    def find_class(self, module, name):
        if name == "Tokenizer" and module.endswith("preprocessing.text"):
            return Tokenizer
        if (module, name) in self._ALLOWED:
            return self._ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_tokenizer(tokenizer_path: str) -> Tokenizer:
    """Load a DECIMER tokenizer.

    Args:
        tokenizer_path (str): tokenizer.json (decimer 3), or the tokenizer_SMILES.pkl
            file of a decimer 2.x model (read without TensorFlow).

    Returns:
        Tokenizer: with index_word and word_index as before.
    """
    if str(tokenizer_path).endswith(".json"):
        return Tokenizer.from_json(tokenizer_path)
    with open(tokenizer_path, "rb") as f:
        return _TokenizerUnpickler(f).load()


def _get_default_path():
    """Directory that holds (or will hold) the downloaded models.

    Looked up when the models are first needed, so that PYSTOW_HOME can still be set
    after DECIMER was imported. Nothing is created here.
    """
    return runtime.pystow.join(runtime.PYSTOW_MODULE, ensure_exists=False)


def get_models(model_urls: dict = None):
    """Download (if missing) and load the tokenizer and both models at once.

    Most callers want load_models() instead. This function does not touch the cached
    models of predict_SMILES().

    Args:
        model_urls (dict): ignored since decimer 3.0 (the models are ONNX files now);
            kept so that old calls still work.

    Returns:
        tuple: (tokenizer, DECIMER_V2, DECIMER_Hand_drawn). The models are callable
            like the TensorFlow SavedModels of decimer 2.x.
    """
    if model_urls is not None:
        warnings.warn(
            "get_models(model_urls) ignores model_urls since decimer 3.0",
            DeprecationWarning,
            stacklevel=2,
        )
    return _load_tokenizer(), _load_model("DECIMER"), _load_model("DECIMER_HandDrawn")


def _model_folder(model_name: str) -> Path:
    spec = V2_MODEL_SPECS[model_name]
    if not spec.url and not runtime.model_dir(spec).joinpath(spec.files[0]).is_file():
        raise RuntimeError(
            f"The ONNX files of the {model_name} model are not published yet. Set "
            f"DECIMER_MODEL_DIR to a directory that contains {spec.folder}/."
        )
    return runtime.ensure_model(spec)


def _load_tokenizer():
    """Ensure the printed-structure model files are present and load its tokenizer.

    The tokenizer of the printed-structure model decodes the output of both models.
    """
    return load_tokenizer(_model_folder("DECIMER") / "tokenizer.json")


def _load_model(model_name: str):
    """Ensure the files of one model are present, then open it with ONNX Runtime."""
    return V2OnnxModel(_model_folder(model_name))


# Module-level names that are filled on first use. Once loaded, an object is stored
# in this module's globals under the same name that decimer 2.8.0 and older bound at
# import, so `from DECIMER.decimer import tokenizer, DECIMER_V2` keeps working.
_lazy_loaders = {
    "tokenizer": _load_tokenizer,
    "DECIMER_V2": lambda: _load_model("DECIMER"),
    "DECIMER_Hand_drawn": lambda: _load_model("DECIMER_HandDrawn"),
}
_load_lock = threading.RLock()


def _lazy(name: str):
    """Return tokenizer, DECIMER_V2 or DECIMER_Hand_drawn, loading it on first use.

    Downloads the files first if they are missing. The lock makes concurrent first
    calls download and load once. A failed download or load is not cached, so the
    next call tries again.
    """
    try:
        return globals()[name]
    except KeyError:
        pass
    with _load_lock:
        if name not in globals():
            globals()[name] = _lazy_loaders[name]()
        return globals()[name]


def __getattr__(name: str):
    """Load tokenizer, DECIMER_V2 and DECIMER_Hand_drawn on first attribute access."""
    if name == "default_path":
        return _get_default_path()
    if name in _lazy_loaders:
        return _lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_models(printed: bool = True, hand_drawn: bool = False) -> None:
    """Download (if missing) and load the models now, instead of at the first prediction.

    Call this once at start-up if the first predict_SMILES() call should not pay for
    the download and the loading, for example in a server or when building an image.
    Models that are already loaded are not loaded again. The tokenizer, which both
    models need, is always loaded.

    Args:
        printed (bool): Load the model for printed chemical structures (the default
            model of predict_SMILES).
        hand_drawn (bool): Also load the hand-drawn model. load_models(hand_drawn=True)
            loads everything that decimer 2.8.0 and older loaded on import.
    """
    with _load_lock:
        _lazy("tokenizer")
        if printed:
            _lazy("DECIMER_V2")
        if hand_drawn:
            _lazy("DECIMER_Hand_drawn")


def detokenize_output(predicted_array) -> str:
    """This function takes the predicted tokens from the DECIMER model and
    returns the decoded SMILES string.

    Args:
        predicted_array: Predicted tokens from DECIMER, shape (1, n)

    Returns:
        (str): SMILES representation of the molecule
    """
    index_word = _lazy("tokenizer").index_word
    outputs = [index_word[int(i)] for i in np.asarray(predicted_array)[0]]
    prediction = (
        "".join([str(elem) for elem in outputs])
        .replace("<start>", "")
        .replace("<end>", "")
    )
    return prediction


def detokenize_output_add_confidence(
    predicted_array,
    confidence_array,
) -> List[Tuple[str, float]]:
    """This function takes the predicted array of tokens as well as the
    confidence values returned by the Transformer Decoder and returns a list of
    tuples that contain each token of the predicted SMILES string and the
    confidence value.

    Args:
        predicted_array: Transformer Decoder output array (predicted tokens), shape (1, n)
        confidence_array: confidence value of each token, shape (n,)

    Returns:
        list: (token, confidence value) for each token
    """
    index_word = _lazy("tokenizer").index_word
    predicted_tokens = np.asarray(predicted_array)[0]
    confidence_values = np.asarray(confidence_array)
    prediction_with_confidence = [
        (
            index_word[int(predicted_tokens[i])],
            confidence_values[i],
        )
        for i in range(len(confidence_values))
    ]
    # remove the start token, and the end token if the model predicted one (an
    # output cut at the maximum length has no end token)
    if prediction_with_confidence and prediction_with_confidence[-1][0] == "<end>":
        prediction_with_confidence_ = prediction_with_confidence[1:-1]
    else:
        prediction_with_confidence_ = prediction_with_confidence[1:]

    decoded_prediction_with_confidence = list(
        [(utils.decoder(tok), conf) for tok, conf in prediction_with_confidence_]
    )

    return decoded_prediction_with_confidence


def _warn_if_cut_off(predicted_array) -> None:
    """Warn if the model stopped at its maximum output length (no end token)."""
    index_word = _lazy("tokenizer").index_word
    predicted = np.asarray(predicted_array)
    if index_word.get(int(predicted[0, -1])) != "<end>":
        warnings.warn(
            "The prediction reached the maximum output length of the model "
            f"({predicted.shape[-1] - 1} tokens) and is probably cut off. "
            "The SMILES string is incomplete. See "
            "https://github.com/Kohulan/DECIMER-Image_Transformer/issues/127",
            UserWarning,
            stacklevel=3,
        )


def predict_SMILES(
    image_input: Union[str, np.ndarray],
    confidence: bool = False,
    hand_drawn: bool = False,
) -> Union[str, Tuple[str, List[Tuple[str, float]]]]:
    """Predicts SMILES representation of a molecule depicted in the given image.

    Args:
        image_input (str or np.ndarray): Path of chemical structure depiction image or a numpy array representing the image.
        confidence (bool): Flag to indicate whether to return confidence values along with SMILES prediction.
        hand_drawn (bool): Flag to indicate whether the molecule in the image is hand-drawn.

    Returns:
        str: SMILES representation of the molecule in the input image. With
            confidence=True, a tuple (SMILES, list of (token, confidence value)).

    Warns:
        UserWarning: if the prediction reached the maximum output length of the
            model, so that the SMILES string is probably cut off.
    """
    chemical_structure = pre_process.decode_image(image_input)

    # The first call downloads the models that are missing and loads the ones it needs
    # (the tokenizer, and the printed or the hand-drawn model); later calls reuse them.
    _lazy("tokenizer")
    model = _lazy("DECIMER_Hand_drawn" if hand_drawn else "DECIMER_V2")
    # A model that a user assigned to this module (for example a TensorFlow
    # SavedModel) works too: its outputs are read as numpy arrays.
    predicted_tokens, confidence_values = model(chemical_structure)
    predicted_tokens = np.asarray(predicted_tokens)
    confidence_values = np.asarray(confidence_values)
    _warn_if_cut_off(predicted_tokens)

    predicted_SMILES = utils.decoder(detokenize_output(predicted_tokens))

    if confidence:
        predicted_SMILES_with_confidence = detokenize_output_add_confidence(
            predicted_tokens, confidence_values
        )
        return predicted_SMILES, predicted_SMILES_with_confidence

    return predicted_SMILES


def main():
    """This function take the path of the image as user input and returns the
    predicted SMILES as output in CLI.

    Agrs:
        str: image_path

    Returns:
        str: predicted SMILES
    """
    if len(sys.argv) != 2:
        print("Usage: {} $image_path".format(sys.argv[0]))
    else:
        SMILES = predict_SMILES(sys.argv[1])
        print(SMILES)


if __name__ == "__main__":
    main()
