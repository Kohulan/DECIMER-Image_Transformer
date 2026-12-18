"""The DECIMER 3 model on ONNX Runtime, and the prediction pipeline around it.

A model folder holds:
- encoder.onnx (+ encoder.onnx.data): image (1, 512, 512, 3) in [-1, 1] -> the
  cross-attention keys ck0..ckN and values cv0..cvN of the image tokens
- step.onnx (+ step.onnx.data): one decoder step with a key/value cache (the "fast
  layout" of training/export_v3): token, pos, k*, v*, ck*, cv* -> logits and the new
  cache rows k_row*, v_row*
- decimer3.json: everything that belongs to the checkpoint: the token list, the
  special token ids, the decode limit and the post-processing rules (with "m7": the
  m7 rules in "m7_rules")

The greedy loop repeats decimer3_jax (train.py greedy_decode, evaluate.py): start with
<start>, take the argmax over the real vocabulary (the padded logits are never
chosen), stop after <end> (kept as the last id) or after max_steps tokens. The text is
built as evaluate.py writes "pred": coordinate-block ids and <pad> are dropped, the
tokens are joined up to <end>, <pad> and <start> are skipped.
"""
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from DECIMER import runtime

CONFIG_FILE = "decimer3.json"


class V3ModelBase:
    """What every DECIMER 3 backend shares: decimer3.json, the record text and
    predict_text(). A backend sets up the model and implements decode_ids()."""

    def __init__(self, folder):
        folder = Path(folder)
        self.folder = folder
        self.config = json.loads((folder / CONFIG_FILE).read_text())
        c = self.config
        self.tokens: List[str] = c["tokens"]
        self.vocab_size = len(self.tokens)
        self.start_id, self.end_id, self.pad_id = c["start_id"], c["end_id"], c["pad_id"]
        self.block_first_id = c["coord_block_first_id"]
        self.max_steps = c["max_decode_steps"]

    @property
    def postprocess_rules(self) -> Sequence[str]:
        return tuple(self.config.get("postprocess", ()))

    @property
    def m7_rules(self) -> Optional[Sequence[str]]:
        """The m7 rules to apply, in their order (decimer3.json "m7_rules"); None: all."""
        rules = self.config.get("m7_rules")
        return None if rules is None else tuple(rules)

    def decode_ids(self, model_input: np.ndarray) -> np.ndarray:
        """Greedy token ids for one model input; ends with <end> unless cut off."""
        raise NotImplementedError

    def text(self, ids: Sequence[int]) -> str:
        """The record text, as evaluate.py writes "pred"."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.pad_id or i >= self.block_first_id:
                continue
            token = self.tokens[i] if i < self.vocab_size else "<unk>"
            if token == "<end>":
                break
            if token != "<start>":
                out.append(token)
        return "".join(out)

    def predict_text(self, model_input: np.ndarray) -> Tuple[str, bool]:
        """(record text, cut_off). cut_off: the decode stopped at max_steps without <end>."""
        ids = self.decode_ids(model_input)
        cut_off = len(ids) == 0 or int(ids[-1]) != self.end_id
        return self.text(ids), cut_off


class V3OnnxModel(V3ModelBase):
    """DECIMER 3: model input (512, 512, 3) float32 in [-1, 1] -> record text."""

    def __init__(self, folder, threads: Optional[int] = None):
        super().__init__(folder)
        folder = self.folder
        self._encoder = runtime.create_session(folder / "encoder.onnx", threads)
        self._step = runtime.create_session(folder / "step.onnx", threads)
        inputs = {i.name: i for i in self._step.get_inputs()}
        self.layers = sum(1 for name in inputs if name.startswith("ck"))
        self._k_shape = tuple(inputs["k0"].shape)
        self._v_shape = tuple(inputs["v0"].shape)
        self._dtype = np.float16 if "float16" in inputs["k0"].type else np.float32

    def decode_ids(self, model_input: np.ndarray) -> np.ndarray:
        """Greedy token ids for one model input; ends with <end> unless cut off."""
        image = np.asarray(model_input, dtype=np.float32)
        if image.ndim == 3:
            image = image[None]
        n = self.layers
        cross = self._encoder.run(None, {"image": image})
        feed = {f"ck{i}": cross[i] for i in range(n)}
        feed.update({f"cv{i}": cross[n + i] for i in range(n)})
        ks = [np.zeros(self._k_shape, self._dtype) for _ in range(n)]
        vs = [np.zeros(self._v_shape, self._dtype) for _ in range(n)]
        feed.update({f"k{i}": ks[i] for i in range(n)})
        feed.update({f"v{i}": vs[i] for i in range(n)})
        ids = []
        token = self.start_id
        for pos in range(self.max_steps):
            feed["token"] = np.array([token], np.int32)
            feed["pos"] = np.array(pos, np.int32)
            out = self._step.run(None, feed)
            for i in range(n):  # the cache arrays are in the feed: update them in place
                ks[i][..., pos:pos + 1] = out[1 + i]
                vs[i][:, :, pos:pos + 1] = out[1 + n + i]
            token = int(np.argmax(out[0][0, :self.vocab_size]))
            ids.append(token)
            if token == self.end_id:
                break
        return np.array(ids, np.int32)
