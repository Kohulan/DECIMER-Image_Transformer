"""Export a DECIMER 2 training checkpoint as the TensorFlow SavedModel that decimer 2.x
downloads (and that training/export_v2/export_onnx.py converts to ONNX).

Needs TensorFlow and, in the working folder, tokenizer.pkl, max_length.pkl and the
checkpoints/ folder. Run from training/ (or with training/ on sys.path):

    python Repack_model.py

Writes DECIMER_Packed_model/.
"""
import os
import pickle

import tensorflow as tf

from decimer_v2_model.predictor import load_checkpoint_model

print(tf.__version__)

# Set GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# load assets
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
max_length = pickle.load(open("max_length.pkl", "rb"))

DECIMER = load_checkpoint_model(tokenizer, max_length, "checkpoints")


class ExportDECIMERPredictor(tf.Module):
    """This class wraps the inference class into a module into tf.Module sub-
    class, with a tf.function on the __call__ method.

    So we could export the model as a tf.saved_model.
    """

    def __init__(self, DECIMER):
        """Import the translator instance."""
        self.DECIMER = DECIMER

    @tf.function
    def __call__(self, Decoded_Image):
        """This function calls the __call__function from the translator class.
        In the tf.function only the output sentence is returned. Thanks to the
        non-strict execution in tf.function any unnecessary values are never
        computed.

        Args:
            Decoded_Image (tf.Tensor): Input array in tf.Eagertensor format.

        Returns:
            Tuple[tf.Tensor, tf.Tensor]: predicted tokens, confidence values
        """

        result = self.DECIMER(Decoded_Image)

        return result


DECIMER_export = ExportDECIMERPredictor(DECIMER)

tf.saved_model.save(
    DECIMER_export,
    export_dir="DECIMER_Packed_model",
    options=tf.saved_model.SaveOptions(experimental_custom_gradients=True),
)
