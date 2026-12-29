"""The DECIMER 2 models on TensorFlow: the optional backend of predict_SMILES(backend="tf").

For backwards compatibility: the original TensorFlow SavedModels of decimer 2.x
(model_urls in DECIMER.decimer), downloaded into the same place as decimer 2.8.1 did
($PYSTOW_HOME/DECIMER-V2/DECIMER_model and DECIMER_HandDrawn_model, with its
.model_url marker), and called as decimer 2.8.1 called them:
model(tf.constant(image)) -> (token ids, confidence values). There is no TensorFlow
version of DECIMER 3.

Needs TensorFlow (pip install decimer[tf]); it is imported only when a model is
loaded. With DECIMER_MODEL_DIR set, the SavedModel folders are taken from that
directory and never downloaded.
"""
import logging
import os
from pathlib import Path

from DECIMER import utils

PYSTOW_MODULE = "DECIMER-V2"
INSTALL_HINT = "backend='tf' needs TensorFlow (the DECIMER 2 SavedModels): pip install decimer[tf]"


def import_tf():
    """tensorflow, or an ImportError that says how to install it."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # as decimer 2.8.1: no TensorFlow log noise
    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error
    logging.getLogger("absl").setLevel("ERROR")
    try:  # as decimer 2.8.1: several models can share one GPU
        for gpu in tf.config.experimental.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass  # the GPUs were already initialised by other TensorFlow code
    return tf


def model_folder(model_name: str, model_url: str) -> Path:
    """The SavedModel folder "<model_name>_model" ("DECIMER" or "DECIMER_HandDrawn").

    Downloaded and unpacked on first use with decimer 2.8.1's utils.ensure_models
    (also again when its .model_url marker names another URL). With
    DECIMER_MODEL_DIR set: that directory, without any download.
    """
    override = os.environ.get("DECIMER_MODEL_DIR")
    if override:
        folder = Path(override) / f"{model_name}_model"
        if not (folder / "saved_model.pb").is_file():
            raise FileNotFoundError(
                f"DECIMER_MODEL_DIR is set, but {folder} does not contain saved_model.pb"
            )
        return folder
    import pystow

    default_path = pystow.join(PYSTOW_MODULE, ensure_exists=False)
    paths = utils.ensure_models(default_path=str(default_path), model_urls={model_name: model_url})
    return Path(paths[model_name])


class V2TFModel:
    """A DECIMER 2 SavedModel. model(image) -> (token ids (1, n), confidence values (n,))
    as TensorFlow tensors, exactly as the SavedModel returns them in decimer 2.8.1.

    image: the output of DECIMER.pre_process.decode_image(), (512, 512, 3) float32.
    The loaded SavedModel itself is .saved_model.
    """

    def __init__(self, folder):
        tf = import_tf()
        self.folder = Path(folder)
        self._tf = tf
        self.saved_model = tf.saved_model.load(str(self.folder))

    def __call__(self, image):
        return self.saved_model(self._tf.constant(image))
