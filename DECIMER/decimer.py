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
from DECIMER.result import DecimerResult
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
        url="https://zenodo.org/records/25454666/files/decimer_v2_printed_onnx.zip?download=1",
        sha256="870869f82790fd94cb7d5949814042519092e76f8769d171736c3172b589c6c4",
        files=_V2_FILES,
    ),
    "DECIMER_HandDrawn": runtime.ModelSpec(
        folder="decimer_v2_hand_drawn_onnx",
        url="https://zenodo.org/records/25454666/files/decimer_v2_hand_drawn_onnx.zip?download=1",
        sha256="6d66df5fce344052671331c342d4749caa8e1f995c6a3eff2bdf3108b3d49790",
        files=_V2_FILES,
    ),
}

# The DECIMER 3 model as ONNX files (exported with training/export_v3/). Its
# decimer3.json lists the post-processing rules. An empty URL: not published yet.
_V3_FILES = ("encoder.onnx", "encoder.onnx.data", "step.onnx", "step.onnx.data", "decimer3.json")
# The default DECIMER 3 model ("auto", "v3"), "DECIMER v3 open": checkpoint
# m7_opentwin_us_rv3 step 853000, trained on openly licensed data only (MIT).
V3_MODEL_SPEC = runtime.ModelSpec(
    folder="decimer_v3_onnx",
    url="https://zenodo.org/records/25454666/files/decimer_v3_onnx.zip?download=1",
    sha256="a2f41d2c36d32ac319f400c92f7e4e4a13bf8293cd80f5f061acd68fd3d0a33f",
    files=_V3_FILES,
)
# The optional DECIMER 3 model (model="v3-nc"): more accurate, but its training data
# includes a CC BY-NC-SA dataset, so the model download has a non-commercial licence.
V3_NC_MODEL_SPEC = runtime.ModelSpec(
    folder="decimer_v3_nc_onnx",
    url="https://zenodo.org/records/25454991/files/decimer_v3_nc_onnx.zip?download=1",
    sha256="7f34a652ddd0d241ec7377ad8bbc488a5fd9d662c734e5ab370a1dcc91267a57",
    files=_V3_FILES,
)
# The same two DECIMER 3 models for the optional PyTorch backend (backend="torch",
# pip install decimer[torch]): model.safetensors converted from the same checkpoints
# with training/export_torch/convert.py, and the decimer3.json of the ONNX folder.
# An empty URL: not published yet.
_V3_TORCH_FILES = ("model.safetensors", "decimer3.json")
V3_TORCH_MODEL_SPEC = runtime.ModelSpec(
    folder="decimer_v3_torch",
    url="https://zenodo.org/records/25454666/files/decimer_v3_torch.zip?download=1",
    sha256="21801872cb3950c23610b87d47879471e5ebef16dc2112e16e73a8130be1b4b4",
    files=_V3_TORCH_FILES,
)
V3_NC_TORCH_MODEL_SPEC = runtime.ModelSpec(
    folder="decimer_v3_nc_torch",
    url="https://zenodo.org/records/25454991/files/decimer_v3_nc_torch.zip?download=1",
    sha256="2d1400da14c9581a9d9fa4ea3698477e968b57177a5ec056c4c0eac3a55e2e23",
    files=_V3_TORCH_FILES,
)
# hand_drawn=True uses DECIMER 3 only if it beats the DECIMER 2 hand-drawn model on
# the 5,088-image hand-drawn benchmark (checked before each release); else DECIMER 2.
# Exact match on the 5,088 images: DECIMER 3 78.0 % (v3-nc: 83.0 %), DECIMER 2
# hand-drawn 72.5 %.
V3_FOR_HAND_DRAWN = True
MODEL_CHOICES = ("auto", "v3", "v3-nc", "v2")
OUTPUT_CHOICES = ("smiles", "cxsmiles")
# How the models run: "onnx" (ONNX Runtime, default; DECIMER 3 and DECIMER 2),
# "torch" (PyTorch, optional; DECIMER 3 only, same predictions as ONNX) or "tf"
# (TensorFlow, optional; DECIMER 2 only: the original SavedModels of decimer 2.x,
# for backwards compatibility).
BACKEND_CHOICES = ("onnx", "torch", "tf")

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


_V3_SPECS = {
    "DECIMER_3": V3_MODEL_SPEC,
    "DECIMER_3_NC": V3_NC_MODEL_SPEC,
    "DECIMER_3_TORCH": V3_TORCH_MODEL_SPEC,
    "DECIMER_3_NC_TORCH": V3_NC_TORCH_MODEL_SPEC,
}


def _model_folder(model_name: str) -> Path:
    return runtime.ensure_model(_V3_SPECS.get(model_name) or V2_MODEL_SPECS[model_name])


def _load_v3_model(model_name: str = "DECIMER_3"):
    """Ensure the files of a DECIMER 3 model are present, then open them.

    model_name: "DECIMER_3" (default model) or "DECIMER_3_NC" (v3-nc) on ONNX Runtime,
    or the same names with "_TORCH" on PyTorch. Without torch, the PyTorch models fail
    with an ImportError before anything is downloaded.
    """
    if model_name.endswith("_TORCH"):
        from DECIMER.v3 import torch_model

        torch_model.import_torch()
        return torch_model.V3TorchModel(_model_folder(model_name))
    from DECIMER.v3.model import V3OnnxModel

    return V3OnnxModel(_model_folder(model_name))


def _v3_name(model: str, backend: str) -> str:
    """The lazy-loader name of a DECIMER 3 model: model "v3" / "v3-nc" (or "auto"),
    backend "onnx" / "torch"."""
    name = "DECIMER_3_NC" if model == "v3-nc" else "DECIMER_3"
    return name + "_TORCH" if backend == "torch" else name


def _check_backend(backend: str) -> None:
    if backend not in BACKEND_CHOICES:
        raise ValueError(f"backend must be one of {BACKEND_CHOICES}, not {backend!r}")


def _check_route(backend: str, v2: bool) -> None:
    """The backend must run the model that the call resolved to (v2: DECIMER 2)."""
    if v2 and backend == "torch":
        raise ValueError(
            "the DECIMER 2 models (model='v2', confidence=True) run on ONNX Runtime or "
            "TensorFlow only; use backend='onnx' or backend='tf' for them"
        )
    if not v2 and backend == "tf":
        raise ValueError(
            "backend='tf' runs only the DECIMER 2 models of decimer 2.x: use model='v2' "
            "(or confidence=True); DECIMER 3 runs with backend='onnx' or 'torch'"
        )


# The DECIMER 2 models on TensorFlow (backend="tf"): the SavedModels of decimer 2.x
# from model_urls, stored where decimer 2.8.1 stored them ($PYSTOW_HOME/DECIMER-V2/).
def _load_tf_model(model_name: str):
    from DECIMER import v2_tf

    v2_tf.import_tf()  # without TensorFlow: fail before anything is downloaded
    return v2_tf.V2TFModel(v2_tf.model_folder(model_name, model_urls[model_name]))


def _load_tf_tokenizer():
    """The tokenizer of the printed-structure SavedModel (assets/tokenizer_SMILES.pkl),
    which decodes the output of both models, as in decimer 2.8.1."""
    from DECIMER import v2_tf

    v2_tf.import_tf()
    folder = v2_tf.model_folder("DECIMER", model_urls["DECIMER"])
    return load_tokenizer(folder / "assets" / "tokenizer_SMILES.pkl")


# Lazy-loader names of the DECIMER 2 tokenizer and models per backend.
_V2_NAMES = {
    "onnx": ("tokenizer", "DECIMER_V2", "DECIMER_Hand_drawn"),
    "tf": ("tokenizer_tf", "DECIMER_V2_TF", "DECIMER_Hand_drawn_TF"),
}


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
    "DECIMER_3": _load_v3_model,
    "DECIMER_3_NC": lambda: _load_v3_model("DECIMER_3_NC"),
    "DECIMER_3_TORCH": lambda: _load_v3_model("DECIMER_3_TORCH"),
    "DECIMER_3_NC_TORCH": lambda: _load_v3_model("DECIMER_3_NC_TORCH"),
    "tokenizer_tf": _load_tf_tokenizer,
    "DECIMER_V2_TF": lambda: _load_tf_model("DECIMER"),
    "DECIMER_Hand_drawn_TF": lambda: _load_tf_model("DECIMER_HandDrawn"),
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
    """Load tokenizer, DECIMER_V2, DECIMER_Hand_drawn, the DECIMER_3* models and the
    TensorFlow models (*_TF, tokenizer_tf) on first access."""
    if name == "default_path":
        return _get_default_path()
    if name in _lazy_loaders:
        return _lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_models(
    printed: bool = True,
    hand_drawn: bool = False,
    v2: bool = False,
    *,
    backend: str = "onnx",
) -> None:
    """Download (if missing) and load the models now, instead of at the first prediction.

    Call this once at start-up if the first predict_SMILES() call should not pay for
    the download and the loading, for example in a server or when building an image.
    Models that are already loaded are not loaded again.

    Args:
        printed (bool): Load the model for printed chemical structures, which is the
            default model of predict_SMILES (DECIMER 3 since decimer 3.0).
        hand_drawn (bool): Also load the model that predict_SMILES(hand_drawn=True)
            uses. With v2=True, also the DECIMER 2 hand-drawn model.
        v2 (bool): Also load the DECIMER 2 printed-structure model (model="v2" or
            confidence=True).
        backend (str): "onnx" (default) or "torch": load the DECIMER 3 model for
            predict_SMILES(backend=...); the DECIMER 2 models (v2=True) are ONNX.
            "tf": the DECIMER 2 TensorFlow SavedModels of decimer 2.x (there is no
            DECIMER 3 on TensorFlow): printed and/or hand_drawn, v2 is ignored.
    """
    _check_backend(backend)
    if backend == "tf":
        with _load_lock:
            tokenizer_name, printed_name, hand_drawn_name = _V2_NAMES["tf"]
            _lazy(tokenizer_name)
            if printed:
                _lazy(printed_name)
            if hand_drawn:
                _lazy(hand_drawn_name)
        return
    with _load_lock:
        if printed:
            _lazy(_v3_name("v3", backend))
        if hand_drawn:
            if V3_FOR_HAND_DRAWN:
                _lazy(_v3_name("v3", backend))
            if v2 or not V3_FOR_HAND_DRAWN:
                _lazy("tokenizer")
                _lazy("DECIMER_Hand_drawn")
        if v2:
            _lazy("tokenizer")
            _lazy("DECIMER_V2")


def detokenize_output(predicted_array, tokenizer=None) -> str:
    """This function takes the predicted tokens from the DECIMER model and
    returns the decoded SMILES string.

    Args:
        predicted_array: Predicted tokens from DECIMER, shape (1, n)
        tokenizer: the DECIMER 2 tokenizer (default: the one of the ONNX models)

    Returns:
        (str): SMILES representation of the molecule
    """
    index_word = (tokenizer or _lazy("tokenizer")).index_word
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
    tokenizer=None,
) -> List[Tuple[str, float]]:
    """This function takes the predicted array of tokens as well as the
    confidence values returned by the Transformer Decoder and returns a list of
    tuples that contain each token of the predicted SMILES string and the
    confidence value.

    Args:
        predicted_array: Transformer Decoder output array (predicted tokens), shape (1, n)
        confidence_array: confidence value of each token, shape (n,)
        tokenizer: the DECIMER 2 tokenizer (default: the one of the ONNX models)

    Returns:
        list: (token, confidence value) for each token
    """
    index_word = (tokenizer or _lazy("tokenizer")).index_word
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


def _warn_if_cut_off(predicted_array, tokenizer=None) -> None:
    """Warn if the model stopped at its maximum output length (no end token)."""
    index_word = (tokenizer or _lazy("tokenizer")).index_word
    predicted = np.asarray(predicted_array)
    if index_word.get(int(predicted[0, -1])) != "<end>":
        warnings.warn(
            "The prediction reached the maximum output length of the model "
            f"({predicted.shape[-1] - 1} tokens) and is probably cut off. "
            "The SMILES string is incomplete. See "
            "https://github.com/Kohulan/DECIMER-Image_Transformer/issues/127",
            UserWarning,
            stacklevel=4,  # _warn_if_cut_off <- _predict_v2 <- predict_SMILES <- caller
        )


def _predict_v2(image_input, confidence: bool, hand_drawn: bool, backend: str = "onnx"):
    """The DECIMER 2 path, unchanged from decimer 2.8.1. backend: "onnx" (the ONNX
    export of the models) or "tf" (the original TensorFlow SavedModels)."""
    chemical_structure = pre_process.decode_image(image_input)

    # The first call downloads the models that are missing and loads the ones it needs
    # (the tokenizer, and the printed or the hand-drawn model); later calls reuse them.
    tokenizer_name, printed_name, hand_drawn_name = _V2_NAMES[backend]
    tokenizer = _lazy(tokenizer_name)
    model = _lazy(hand_drawn_name if hand_drawn else printed_name)
    # A model that a user assigned to this module (for example a TensorFlow
    # SavedModel) works too: its outputs are read as numpy arrays.
    predicted_tokens, confidence_values = model(chemical_structure)
    predicted_tokens = np.asarray(predicted_tokens)
    confidence_values = np.asarray(confidence_values)
    _warn_if_cut_off(predicted_tokens, tokenizer)

    predicted_SMILES = utils.decoder(detokenize_output(predicted_tokens, tokenizer))

    if confidence:
        predicted_SMILES_with_confidence = detokenize_output_add_confidence(
            predicted_tokens, confidence_values, tokenizer
        )
        return predicted_SMILES, predicted_SMILES_with_confidence

    return predicted_SMILES


def predict_SMILES(
    image_input: Union[str, np.ndarray],
    confidence: bool = False,
    hand_drawn: bool = False,
    *,
    model: str = "auto",
    output: str = "smiles",
    postprocess: bool = True,
    backend: str = "onnx",
    coordinates: bool = False,
    second_look: bool = True,
) -> Union[str, Tuple[str, List[Tuple[str, float]]], DecimerResult]:
    """Predicts SMILES representation of a molecule depicted in the given image.

    Args:
        image_input (str or np.ndarray): Path of chemical structure depiction image or a numpy array representing the image.
        confidence (bool): Deprecated. Return (SMILES, list of (token, confidence
            value)) from the DECIMER 2 model, as in decimer 2.x. DECIMER 3 gives no
            confidence values.
        hand_drawn (bool): Flag to indicate whether the molecule in the image is hand-drawn.
        model (str): "auto" (default): DECIMER 3 (also for hand_drawn=True), except
            for confidence=True, which uses DECIMER 2. "v3": always DECIMER 3.
            "v3-nc": the more accurate DECIMER 3 model whose training data includes
            a CC BY-NC-SA dataset (non-commercial licence; a separate download).
            "v2": the DECIMER 2 models of decimer 2.x (printed, or hand-drawn with
            hand_drawn=True).
        output (str): "smiles" (default): plain SMILES; R-group atoms are "*".
            "cxsmiles": CXSMILES, with R-group labels and other extensions in the
            |...| field (DECIMER 3 only; DECIMER 2 gives plain SMILES).
        postprocess (bool): DECIMER 3 only: apply the post-processing rules of the
            model (hybrid preprocessing rule C, abbreviation expansion, ...). Needs
            RDKit. Default True.
        backend (str): How the model runs. "onnx" (default): ONNX Runtime, all
            models. "torch": PyTorch, DECIMER 3 only (pip install decimer[torch]
            and its own model download); same predictions as "onnx". It runs
            on a CUDA GPU if torch sees one, else on the CPU; DECIMER_DEVICE
            ("cpu", "cuda", "cuda:1", ...) sets the device, read when the
            model is first loaded. "tf":
            TensorFlow, DECIMER 2 only (model="v2" or confidence=True; pip install
            decimer[tf]): the original SavedModels of decimer 2.x, run as decimer
            2.8.1 ran them, for backwards compatibility.
        coordinates (bool): DECIMER 3 only (model "auto", "v3" or "v3-nc"; backend
            "onnx" or "torch"; not with confidence=True). Also return 2D atom
            coordinates: the model writes a coordinate block after the SMILES, read
            from the image. Returns a DecimerResult instead of a string: .smiles is
            the string the call returns without coordinates=True, .molblock a MOL
            block with the coordinates (None if RDKit cannot read the prediction),
            .coordinate_source "image" (all atoms from the image), "image +
            generated" (the atoms that pass the checks from the image, the rest laid
            out by RDKit) or "generated" (all laid out by RDKit), .atom_sources the
            source of each atom of the MOL block. The decode is a little longer (the
            block); the SMILES is the same. Needs RDKit.
        second_look (bool): DECIMER 3 only: read the image again when one reading may
            not be enough, and keep the best reading: without a caption (a compound
            number or a name next to the drawing), and in two more versions when the
            model is not sure. Default True. Most printed structures are still read
            once. False: the predictions of decimer 3.0 (except on dark or strongly
            coloured backgrounds, which 3.0 could turn into a blank picture).
            postprocess=False switches it off as well.

    Returns:
        str: SMILES representation of the molecule in the input image. With
            confidence=True, a tuple (SMILES, list of (token, confidence value)).
            With coordinates=True, a DecimerResult (str(result) is result.smiles).

    Warns:
        UserWarning: if the prediction reached the maximum output length of the
            model, so that the SMILES string is probably cut off.
        DeprecationWarning: for confidence=True.
    """
    if model not in MODEL_CHOICES:
        raise ValueError(f"model must be one of {MODEL_CHOICES}, not {model!r}")
    if output not in OUTPUT_CHOICES:
        raise ValueError(f"output must be 'smiles' or 'cxsmiles', not {output!r}")
    _check_backend(backend)
    if coordinates:
        if confidence or model == "v2" or backend == "tf":
            raise ValueError(
                "coordinates=True needs DECIMER 3 (model 'auto', 'v3' or 'v3-nc' with "
                "backend 'onnx' or 'torch', without confidence=True)"
            )
        if model == "auto" and hand_drawn and not V3_FOR_HAND_DRAWN:
            raise ValueError(
                "coordinates=True needs DECIMER 3; hand_drawn=True uses DECIMER 2 in this "
                "version: pass model='v3'"
            )
    if confidence:
        if model in ("v3", "v3-nc"):
            raise ValueError(
                "DECIMER 3 gives no confidence values; use model='v2' for them"
            )
        _check_route(backend, v2=True)
        warnings.warn(
            "confidence=True uses the DECIMER 2 model and will be removed in a "
            "future release; DECIMER 3 gives no confidence values",
            DeprecationWarning,
            stacklevel=2,
        )
        return _predict_v2(image_input, confidence=True, hand_drawn=hand_drawn,
                           backend=backend)
    use_v2 = model == "v2" or (model == "auto" and hand_drawn and not V3_FOR_HAND_DRAWN)
    _check_route(backend, v2=use_v2)
    if use_v2:
        return _predict_v2(image_input, confidence=False, hand_drawn=hand_drawn,
                           backend=backend)

    from DECIMER.v3 import pipeline as v3_pipeline
    from DECIMER.v3 import prep as v3_prep

    trimmed = v3_prep.trim_image(image_input)  # an unreadable image fails here, before any download
    v3_model = _lazy(_v3_name(model, backend))
    if coordinates:
        smiles, cut_off = v3_pipeline.predict_with_coordinates(
            v3_model, image_input, trimmed, postprocess=postprocess, output=output,
            second_look=second_look,
        )
    else:
        smiles, cut_off = v3_pipeline.predict(
            v3_model, image_input, trimmed, postprocess=postprocess, output=output,
            second_look=second_look,
        )
    if cut_off:
        warnings.warn(
            "The prediction reached the maximum output length of the model "
            f"({v3_model.max_steps} tokens) and is probably cut off. "
            "The SMILES string is incomplete.",
            UserWarning,
            stacklevel=2,
        )
    return smiles


def main():
    """Command line: print the SMILES of one image.

    decimer IMAGE [--hand-drawn] [--model auto|v3|v3-nc|v2] [--output smiles|cxsmiles]
                  [--no-postprocess] [--no-second-look] [--backend onnx|torch|tf]
                  [--coordinates]

    The options are those of predict_SMILES. --coordinates prints the MOL block with the
    2D atom coordinates instead of the SMILES (a .mol file: decimer IMAGE --coordinates >
    out.mol); if RDKit cannot read the prediction, it prints nothing, writes the SMILES
    to stderr and exits with status 1. Without an image, print the usage.
    """
    import argparse

    if len(sys.argv) < 2:
        print("Usage: {} $image_path".format(sys.argv[0]))
        return
    parser = argparse.ArgumentParser(
        prog="decimer", description="Print the SMILES of a chemical structure image."
    )
    parser.add_argument("image", help="path of the image")
    parser.add_argument("--hand-drawn", action="store_true",
                        help="the structure is hand-drawn (predict_SMILES hand_drawn=True)")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="auto")
    parser.add_argument("--output", choices=OUTPUT_CHOICES, default="smiles")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="DECIMER 3 only: skip the post-processing rules")
    parser.add_argument("--no-second-look", action="store_true",
                        help="DECIMER 3 only: never read the image again without its caption "
                             "or when the model is not sure (faster; as decimer 3.0)")
    parser.add_argument("--backend", choices=BACKEND_CHOICES, default="onnx",
                        help="onnx (default), torch (DECIMER 3 on PyTorch, pip install "
                             "decimer[torch]) or tf (DECIMER 2 on TensorFlow, pip install "
                             "decimer[tf])")
    parser.add_argument("--coordinates", action="store_true",
                        help="DECIMER 3 only: print the MOL block with the 2D atom "
                             "coordinates instead of the SMILES")
    args = parser.parse_args()
    options = dict(hand_drawn=args.hand_drawn, model=args.model, output=args.output,
                   postprocess=not args.no_postprocess, backend=args.backend,
                   second_look=not args.no_second_look)
    if not args.coordinates:
        print(predict_SMILES(args.image, **options))
        return
    result = predict_SMILES(args.image, coordinates=True, **options)
    if result.molblock is None:
        print(f"no MOL block: RDKit cannot read the prediction {result.smiles!r}",
              file=sys.stderr)
        sys.exit(1)
    else:
        print(result.molblock, end="")


if __name__ == "__main__":
    main()
