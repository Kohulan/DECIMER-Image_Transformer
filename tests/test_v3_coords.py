"""predict_SMILES(..., coordinates=True): the forced coordinate block, its parsing and the
atom coordinates. Offline except the tests marked model."""
import numpy as np
import pytest

from DECIMER.v3.model import BLOCK_CLOSE, BLOCK_OPEN, CXSMI_CLOSE, ForcedBlock, V3ModelBase


# ---------------------------------------------------------------------------
# The forced-block rule
# ---------------------------------------------------------------------------
class ForcedRow:
    """Reference: ForcedRow copied verbatim from DECIMER_V3
    analysis/coordft_eval/scripts/decode_onnx.py (the decode of the coordinate study)."""

    def __init__(self, end_id, V, B, open_id, close_id, cx_close_id):
        self.end_id, self.V, self.B = end_id, V, B
        self.open_id, self.close_id, self.cx_close_id = open_id, close_id, cx_close_id
        self.ids = []
        self.seen_cx = self.opened = self.forced = self.closed = self.done = False
        self.fpos, self.p_open, self.n_off = -1, 0.0, 0

    def push(self, logits):
        pos = len(self.ids)
        logits = np.asarray(logits)[:self.V]
        am = int(np.argmax(logits))
        if self.forced and self.closed:
            nxt = self.end_id
        elif self.forced:
            nxt = self.B + int(np.argmax(logits[self.B:]))
            self.n_off += int(am != nxt)
        elif not self.opened and self.seen_cx and am == self.end_id:
            nxt, self.forced, self.fpos = self.open_id, True, pos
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


# A small vocabulary: 0 <pad>, 1 <start>, 2 <end>, 3 <cxsmi>, 4 </cxsmi>, 5 C, 6 O,
# 7 ( 8 ), then the block tokens 9 open, 10 close, 11-13 angle tokens; 16 padded logits.
TOKENS = ["<pad>", "<start>", "<end>", "<cxsmi>", CXSMI_CLOSE, "C", "O", "(", ")",
          BLOCK_OPEN, BLOCK_CLOSE, "α", "β", "γ"]
V, B, PADDED = len(TOKENS), 9, 16
END, OPEN, CLOSE, CX = 2, 9, 10, 4


def _logits_for(seq, rng, noise=1.0):
    """Logits whose argmax follows seq (an id per step); random elsewhere."""
    rows = []
    for want in seq:
        lg = rng.normal(0, noise, PADDED).astype(np.float32)
        lg[want] = lg.max() + rng.uniform(0.1, 3)
        rows.append(lg)
    return rows


def _run(rule, rows, max_steps=64):
    for pos in range(max_steps):
        rule.push(rows[min(pos, len(rows) - 1)])
        if rule.done:
            break
    return rule


def _pair():
    return (ForcedBlock(END, V, B, OPEN, CLOSE, CX), ForcedRow(END, V, B, OPEN, CLOSE, CX))


@pytest.mark.parametrize("seed", range(300))
def test_forced_rule_matches_the_study_rule_id_for_id(seed):
    rng = np.random.default_rng(seed)
    kind = seed % 5
    if kind == 0:    # greedy wants <end> after </cxsmi>: the block is forced
        seq = [3, 5, 6, 4, 2] + list(rng.integers(0, PADDED, 30))
    elif kind == 1:  # the model opens the block itself
        seq = [3, 5, 4, 9, 11, 12, 10, 2]
    elif kind == 2:  # <end> before </cxsmi>: no block
        seq = [3, 5, 5, 2]
    elif kind == 3:  # the padded logits are never chosen
        seq = [3, 5, 4] + [15] * 5 + [2]
    else:            # random logits: the rule decides everything
        seq = list(rng.integers(0, PADDED, 64))
    rows = _logits_for(seq, rng) if kind != 4 else [rng.normal(0, 1, PADDED).astype(np.float32)
                                                    for _ in range(64)]
    new, ref = _pair()
    _run(new, rows)
    _run(ref, rows)
    assert new.ids == ref.ids
    assert (new.forced, new.force_pos, new.closed, new.n_off, new.done) == \
        (ref.forced, ref.fpos, ref.closed, ref.n_off, ref.done)
    assert new.p_open == ref.p_open
    assert all(i < V for i in new.ids)


def test_a_forced_block_has_only_block_tokens_then_end():
    rng = np.random.default_rng(0)
    # greedy: <cxsmi> C </cxsmi> <end>, then the logits prefer text tokens
    rows = _logits_for([3, 5, 4, 2, 5, 6, 12, 5, 5, 10, 5, 5], rng)
    for r in rows[4:]:
        r[CLOSE] = r[11:14].max() + 0.5 if r is rows[8] else r[CLOSE] - 10
    rule = _run(ForcedBlock(END, V, B, OPEN, CLOSE, CX), rows)
    assert rule.forced and rule.force_pos == 3 and rule.ids[3] == OPEN
    k = rule.ids.index(CLOSE)
    assert all(i >= B for i in rule.ids[3:k + 1])
    assert rule.ids[k + 1:] == [END] and rule.closed


class _StepModel(V3ModelBase):
    """A V3ModelBase with scripted logits (no model files)."""

    def __init__(self, seq, max_steps=40):
        self.folder = "fake"
        self.tokens = TOKENS
        self.vocab_size = V
        self.start_id, self.end_id, self.pad_id = 1, END, 0
        self.block_first_id = B
        self.max_steps = max_steps
        self.rows = _logits_for(seq, np.random.default_rng(1))

    def decode_ids(self, model_input):
        ids = []
        for pos in range(self.max_steps):
            t = int(np.argmax(self.rows[min(pos, len(self.rows) - 1)][:V]))
            ids.append(t)
            if t == END:
                break
        return np.array(ids, np.int32)

    def step_function(self, model_input):
        return lambda token, pos: self.rows[min(pos, len(self.rows) - 1)]


def test_decode_with_block_keeps_the_text_and_cut_off_of_the_plain_decode():
    m = _StepModel([3, 5, 6, 4, 2, 11, 12, 10, 5])
    bd = m.decode_with_block(None)
    assert (bd.text, bd.cut_off) == m.predict_text(None) == ("<cxsmi>CO</cxsmi>", False)
    assert bd.forced and bd.block == BLOCK_OPEN + "αβ" + BLOCK_CLOSE
    # a forced block that never closes: cut off by max_steps, but the text is complete
    m = _StepModel([3, 5, 4, 2] + [11] * 50, max_steps=12)
    bd = m.decode_with_block(None)
    assert bd.forced and not bd.closed and bd.ids[-1] != END
    assert (bd.text, bd.cut_off) == m.predict_text(None) == ("<cxsmi>C</cxsmi>", False)
    # a self-opened block: plain greedy, the block is every block token before <end>
    m = _StepModel([3, 5, 4, 9, 13, 10, 2])
    bd = m.decode_with_block(None)
    assert not bd.forced and bd.block == BLOCK_OPEN + "γ" + BLOCK_CLOSE
    assert list(bd.ids) == list(m.decode_ids(None))
    # a cut-off text stays cut off
    m = _StepModel([3] + [5] * 60, max_steps=10)
    bd = m.decode_with_block(None)
    assert (bd.text, bd.cut_off) == m.predict_text(None) and bd.cut_off and bd.block == ""
