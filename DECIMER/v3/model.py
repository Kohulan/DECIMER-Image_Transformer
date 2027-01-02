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

decode_with_block() (predict_SMILES(..., coordinates=True)) is the same greedy loop
with the forced coordinate-block rule of the DECIMER 3 coordinate study (ForcedBlock);
decode_ids() and predict_text(), the default path, do not use it.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from DECIMER import runtime

CONFIG_FILE = "decimer3.json"
# The tokens of the forced coordinate block (decimer3_jax.coordtext OPEN / CLOSE) and the
# end of the CXSMILES part of the record; their ids are looked up in the token list.
BLOCK_OPEN, BLOCK_CLOSE, CXSMI_CLOSE = "\u00ab", "\u00bb", "</cxsmi>"


class ForcedBlock:
    """One row of the greedy loop with the forced coordinate-block rule.

    Ported from ForcedRow (DECIMER_V3 analysis/coordft_eval/scripts/decode_onnx.py), the
    batch-1 form of forced_decode in analysis/coord_real/forced_block.py:
    - greedy: argmax over the real vocabulary (logits[:vocab_size]);
    - when the greedy choice is <end>, </cxsmi> was written and no block-open token was
      written, the block-open token is written instead ("forced");
    - inside a forced block only block tokens (ids >= block_first_id) can be chosen;
    - after the close token of a forced block, <end>.
    A row in which the model opens the block itself stays plain greedy. Until the block
    is forced, every choice is the plain greedy one, so the text part is that of
    decode_ids().

    push(logits) -> the next id; .done after <end>. Diagnostics as ForcedRow: forced,
    force_pos (index of the forced open token in .ids, -1 if none), closed, n_off (steps
    in the forced block where the plain argmax was not a block token), p_open (softmax
    probability of the open token at the forced step).
    """

    def __init__(self, end_id: int, vocab_size: int, block_first_id: int, open_id: int,
                 close_id: int, cx_close_id: int):
        self.end_id, self.V, self.B = end_id, vocab_size, block_first_id
        self.open_id, self.close_id, self.cx_close_id = open_id, close_id, cx_close_id
        self.ids: List[int] = []
        self.seen_cx = self.opened = self.forced = self.closed = self.done = False
        self.logps: List[float] = []  # of the plain greedy choices, up to the forced block
        self.force_pos, self.p_open, self.n_off = -1, 0.0, 0

    def push(self, logits) -> int:
        pos = len(self.ids)
        logits = np.asarray(logits)[:self.V]
        am = int(np.argmax(logits))
        if not self.forced:
            self.logps.append(_log_probability(logits, am))
        if self.forced and self.closed:
            nxt = self.end_id
        elif self.forced:
            nxt = self.B + int(np.argmax(logits[self.B:]))
            self.n_off += int(am != nxt)
        elif not self.opened and self.seen_cx and am == self.end_id:
            nxt, self.forced, self.force_pos = self.open_id, True, pos
            lg = logits.astype(np.float64)
            e = np.exp(lg - lg.max())
            self.p_open = float(e[self.open_id] / e.sum())
        else:
            nxt = am
        if self.forced and nxt == self.close_id:
            self.closed = True
        self.opened = self.opened or nxt == self.open_id
        self.seen_cx = self.seen_cx or nxt == self.cx_close_id
        self.ids.append(nxt)
        self.done = nxt == self.end_id
        return nxt


def _log_probability(logits: np.ndarray, chosen: int) -> float:
    """Of the token `chosen`, the natural logarithm of its softmax probability."""
    lg = np.asarray(logits, np.float64)
    lg = lg - lg.max()
    return float(lg[chosen] - np.log(np.exp(lg).sum()))


def _how_sure(logps: Sequence[float]) -> Tuple[float, float]:
    """(probability of the least sure token, mean log-probability) of a decode."""
    if not logps:
        return 0.0, float("-inf")
    return float(np.exp(min(logps))), sum(logps) / len(logps)


@dataclass(frozen=True)
class Reading:
    """What the model reads in one picture, and how sure it is (V3ModelBase.read()).

    text and cut_off are those of predict_text(). least_sure: the probability of the token
    the model was least sure of. DECIMER 3 was trained with label smoothing, so a sure token
    has about 0.9, not 1. mean_logp: the mean log-probability of the tokens. Both compare
    readings of one image; they are not the probability that the structure is right.
    """

    text: str
    cut_off: bool
    least_sure: float
    mean_logp: float


@dataclass(frozen=True)
class BlockDecode:
    """The result of V3ModelBase.decode_with_block() for one model input.

    text and cut_off are those of predict_text() on the same input (the text part of
    the decode is the plain greedy one). block: the coordinate-block tokens as one
    string (with the open and close tokens), "" if none; for a forced block, the block
    tokens after the forced open token, else every block token before <end> (as the
    coordinate study wrote "pred_block"). least_sure and mean_logp: as in Reading, for the
    text part.
    """

    ids: Tuple[int, ...]
    text: str
    cut_off: bool
    block: str
    forced: bool
    force_pos: int
    closed: bool
    n_off: int
    p_open: float
    least_sure: float = 0.0
    mean_logp: float = float("-inf")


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

    def read(self, model_input: np.ndarray) -> Reading:
        """predict_text() with the confidence of the decode."""
        step = self.step_function(model_input)
        token, ids, logps = self.start_id, [], []
        for pos in range(self.max_steps):
            logits = np.asarray(step(token, pos))[:self.vocab_size]
            token = int(np.argmax(logits))
            ids.append(token)
            logps.append(_log_probability(logits, token))
            if token == self.end_id:
                break
        cut_off = not ids or ids[-1] != self.end_id
        return Reading(self.text(ids), cut_off, *_how_sure(logps))

    # -- the coordinate decode (predict_SMILES(..., coordinates=True)) ---------------
    def step_function(self, model_input: np.ndarray) -> Callable[[int, int], np.ndarray]:
        """A function (token id, position) -> the logits of the next token as a numpy
        array (at least vocab_size values), for one model input. Positions are fed in
        order 0, 1, 2, ... A backend implements this for read() and decode_with_block()."""
        raise NotImplementedError

    def block_token_ids(self) -> Tuple[int, int, int]:
        """Ids of the block-open token, the block-close token and </cxsmi>."""
        missing = [t for t in (BLOCK_OPEN, BLOCK_CLOSE, CXSMI_CLOSE) if t not in self.tokens]
        if missing or self.block_first_id >= self.vocab_size:
            raise ValueError(f"{self.folder}: this model has no coordinate-block tokens")
        ids = tuple(self.tokens.index(t) for t in (BLOCK_OPEN, BLOCK_CLOSE, CXSMI_CLOSE))
        if min(ids[:2]) < self.block_first_id or ids[2] >= self.block_first_id:
            raise ValueError(f"{self.folder}: unexpected ids of the coordinate-block tokens")
        return ids

    def decode_with_block(self, model_input: np.ndarray) -> BlockDecode:
        """The greedy decode with the forced coordinate block (ForcedBlock)."""
        open_id, close_id, cx_close_id = self.block_token_ids()
        row = ForcedBlock(self.end_id, self.vocab_size, self.block_first_id, open_id,
                          close_id, cx_close_id)
        step = self.step_function(model_input)
        token = self.start_id
        for pos in range(self.max_steps):
            token = row.push(step(token, pos))
            if row.done:
                break
        ids = row.ids
        if row.forced:
            # the plain greedy decode stopped with <end> where the block was forced
            cut_off = False
            tail = ids[row.force_pos:]
        else:
            cut_off = len(ids) == 0 or ids[-1] != self.end_id
            tail = ids
        block = []
        for i in tail:
            if i == self.end_id:
                break
            if i >= self.block_first_id:
                block.append(self.tokens[i])
        least_sure, mean_logp = _how_sure(row.logps)
        return BlockDecode(ids=tuple(ids), text=self.text(ids), cut_off=cut_off,
                           least_sure=least_sure, mean_logp=mean_logp,
                           block="".join(block), forced=row.forced, force_pos=row.force_pos,
                           closed=row.closed, n_off=row.n_off, p_open=row.p_open)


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

    def step_function(self, model_input: np.ndarray) -> Callable[[int, int], np.ndarray]:
        """The steps of decode_ids() for decode_with_block(): same encoder run, same
        cache, same step feed; returns the logits row of each step."""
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

        def step(token: int, pos: int) -> np.ndarray:
            feed["token"] = np.array([token], np.int32)
            feed["pos"] = np.array(pos, np.int32)
            out = self._step.run(None, feed)
            for i in range(n):
                ks[i][..., pos:pos + 1] = out[1 + i]
                vs[i][:, :, pos:pos + 1] = out[1 + n + i]
            return out[0][0]

        return step
