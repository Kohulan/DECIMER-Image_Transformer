"""Predict SMILES with the DECIMER 2 training checkpoints (downloaded from Zenodo on the
first run). Needs TensorFlow <= 2.10. Run from training/ (or with training/ on sys.path):

    python Predictor_usingCheckpoints.py IMAGE

Prints the SMILES, then each token with its confidence value.
"""
import os
import pickle
import sys
from typing import List
from typing import Tuple

import pystow
import tensorflow as tf

import DECIMER.pre_process as pre_process
import DECIMER.utils as utils

if int(tf.__version__.split(".")[1]) > 10:
    raise ImportError("Please use tensorflow 2.10 when working with the checkpoints.")

from decimer_v2_model.predictor import detokenize_output  # noqa: E402
from decimer_v2_model.predictor import detokenize_output_add_confidence  # noqa: E402
from decimer_v2_model.predictor import load_checkpoint_model  # noqa: E402

print(tf.__version__)

# Set GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Set path
default_path = pystow.join("DECIMER-V2")

# model download location
checkpoint_url = "https://zenodo.org/record/8093783/files/DECIMER_512_checkpoints.zip"
checkpoint_path = str(default_path) + "/DECIMER_checkpoints/"

if not os.path.exists(checkpoint_path):
    utils.download_trained_weights(checkpoint_url, default_path)

# load assets
tokenizer = pickle.load(
    open(
        default_path.as_posix() + "/DECIMER_model/assets/tokenizer_SMILES.pkl",
        "rb",
    )
)
max_length = 302

DECIMER = load_checkpoint_model(tokenizer, max_length, checkpoint_path)


def predict_SMILES_with_confidence(image_path: str) -> List[Tuple[str, float]]:
    """This function takes an image path (str) and returns a list of tuples
    that contain each token of the predicted SMILES string and the confidence
    level from the last layer of the Transformer decoder.

    Args:
        image_path (str): Path of chemical structure depiction image

    Returns:
        (List[Tuple[str, float]]): Tuples that contain the tokens and the confidence
            values of the predicted SMILES
    """
    decodedImage = pre_process.decode_image(image_path)
    predicted_tokens, confidence_values = DECIMER(tf.constant(decodedImage))
    return detokenize_output_add_confidence(
        predicted_tokens, confidence_values, tokenizer
    )


def predict_SMILES(image_path: str) -> str:
    """This function takes an image path (str) and returns the SMILES
    representation of the depicted molecule (str).

    Args:
        image_path (str): Path of chemical structure depiction image

    Returns:
        (str): SMILES representation of the molecule in the input image
    """
    decodedImage = pre_process.decode_image(image_path)
    predicted_tokens, _ = DECIMER(tf.constant(decodedImage))
    return utils.decoder(detokenize_output(predicted_tokens, tokenizer))


def main():
    if len(sys.argv) != 2:
        print("Usage: {} $image_path".format(sys.argv[0]))
    else:
        SMILES = predict_SMILES(sys.argv[1])
        print(SMILES)
        SMILES_with_confidence = predict_SMILES_with_confidence(sys.argv[1])
        for tup in SMILES_with_confidence:
            print(tup)


if __name__ == "__main__":
    main()
