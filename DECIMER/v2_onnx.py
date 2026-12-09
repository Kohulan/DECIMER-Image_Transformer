"""The DECIMER v2 models (printed and hand-drawn) on ONNX Runtime.

Each model is three ONNX graphs, exported from the v2 TensorFlow SavedModel with
training/export_v2/export_onnx.py:
- encoder.onnx: image (1, 512, 512, 3) -> image embedding (1, 256, 512)
- decoder_init.onnx: image embedding -> cross-attention keys and values
- decoder_step.onnx: one decoder step with a key/value cache
The greedy loop below repeats the loop of the SavedModel: start token, at most
302 steps, stop after the end token, confidence = softmax probability of the
chosen token, slot 0 of the confidence array is 0.0.
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from DECIMER import runtime
from DECIMER.tokenizer import Tokenizer

MAX_LENGTH = 302
_LAYERS, _HEADS, _DEPTH = 6, 8, 64


class TensorLike(np.ndarray):
    """A numpy array that also has .numpy(), as the tf.Tensor outputs of decimer 2.x.

    Indexing keeps the type, so model_output[0, -1].numpy() works as before.
    """

    def numpy(self):
        array = np.asarray(self)
        return array[()] if array.ndim == 0 else array.copy()

    def __getitem__(self, key):
        item = super().__getitem__(key)
        if not isinstance(item, np.ndarray):
            item = np.asarray(item).view(TensorLike)
        return item


def _tensor_like(array: np.ndarray) -> TensorLike:
    return np.asarray(array).view(TensorLike)


class V2OnnxModel:
    """Callable like the v2 SavedModel: model(image) -> (token ids, confidences).

    image: the output of DECIMER.pre_process.decode_image(), shape (512, 512, 3)
    or (1, 512, 512, 3). Returns token ids, int32 with shape (1, n), and the
    confidence values, float32 with shape (n,). Both also have .numpy().
    """

    def __init__(self, folder, threads: Optional[int] = None):
        folder = Path(folder)
        self.folder = folder
        self.tokenizer = Tokenizer.from_json(folder / "tokenizer.json")
        self.start_id = self.tokenizer.word_index["<start>"]
        self.end_id = self.tokenizer.word_index["<end>"]
        self.pad_id = self.tokenizer.word_index.get("<pad>", 0)
        self._encoder = runtime.create_session(folder / "encoder.onnx", threads)
        self._init = runtime.create_session(folder / "decoder_init.onnx", threads)
        self._step = runtime.create_session(folder / "decoder_step.onnx", threads)

    def encode(self, image) -> np.ndarray:
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 3:
            image = image[None]
        return self._encoder.run(None, {"image": image})[0]

    def decode(self, embedding: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cross_k, cross_v = self._init.run(None, {"enc": embedding})
        shape = (_LAYERS, 1, _HEADS, MAX_LENGTH, _DEPTH)
        past_k = np.zeros(shape, dtype=np.float32)
        past_v = np.zeros(shape, dtype=np.float32)
        pad_mask = np.zeros((1, 1, 1, MAX_LENGTH), dtype=np.float32)
        ids = [self.start_id]
        confidences = [0.0]
        for t in range(MAX_LENGTH):
            pad_mask[0, 0, 0, t] = 1.0 if ids[-1] == self.pad_id else 0.0
            _, probs, new_k, new_v = self._step.run(None, {
                "token": np.array([[ids[-1]]], dtype=np.int32),
                "pos": np.array([t], dtype=np.int32),
                "past_k": past_k[:, :, :, :t],
                "past_v": past_v[:, :, :, :t],
                "cross_k": cross_k,
                "cross_v": cross_v,
                "pad_mask": pad_mask[:, :, :, : t + 1],
            })
            past_k[:, :, :, t: t + 1] = new_k
            past_v[:, :, :, t: t + 1] = new_v
            token = int(np.argmax(probs[0]))  # first index on ties, as tf.argmax
            ids.append(token)
            confidences.append(float(probs[0, token]))
            if token == self.end_id:
                break
        return (np.array([ids], dtype=np.int32),
                np.array(confidences, dtype=np.float32))

    def __call__(self, image) -> Tuple[TensorLike, TensorLike]:
        ids, confidences = self.decode(self.encode(image))
        return _tensor_like(ids), _tensor_like(confidences)
