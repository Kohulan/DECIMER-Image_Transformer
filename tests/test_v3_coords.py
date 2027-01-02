"""predict_SMILES(..., coordinates=True): the forced coordinate block, its parsing and the
atom coordinates. Offline except the tests marked model."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from DECIMER import DecimerResult, predict_SMILES
from DECIMER.v3 import coordtext as ct
from DECIMER.v3.model import BLOCK_CLOSE, BLOCK_OPEN, CXSMI_CLOSE, ForcedBlock, V3ModelBase
from DECIMER.v3.record import tokenize

coords = pytest.importorskip("DECIMER.v3.coords")
pytest.importorskip("rdkit")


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


# ---------------------------------------------------------------------------
# Parsing the block (port of decimer3_jax coordtext / graph)
# ---------------------------------------------------------------------------
FIXTURE = Path(__file__).resolve().parent / "coords_fixture.json"


def _fixture_rows():
    return json.loads(FIXTURE.read_text())["rows"]


@pytest.mark.parametrize("row", _fixture_rows())
def test_the_parser_gives_the_numbers_of_the_original(row):
    # parents and xy were written by the original decimer3_jax code on real model outputs
    _, parents = ct.parse_tree(tokenize(row["text"]))
    assert parents == row["parents"]
    xy = ct.decode(parents, list(row["block"]))
    if row["xy"] is None:
        assert xy is None
    else:
        assert xy is not None and np.array_equal(xy, np.array(row["xy"], np.float64))
    # decode_prefix places the same atoms as decode as far as the block fits
    pxy, k = ct.decode_prefix(parents, list(row["block"]))
    if xy is not None:
        assert k == len(parents) and np.array_equal(pxy, xy)
    else:
        assert 0 < k <= len(parents)


def test_the_fixture_covers_valid_and_invalid_blocks():
    rows = _fixture_rows()
    assert sum(r["xy"] is None for r in rows) >= 5 and sum(r["xy"] is not None for r in rows) >= 5
    assert any("." in r["text"] for r in rows) and any("ϛ" in r["block"] for r in rows)


def test_a_known_block():
    # ethanol drawn as a zigzag: C0 at the origin, C1 at 60 degrees, O2 turned by -60 degrees
    text = "<cxsmi>CCO</cxsmi>"
    _, parents = ct.parse_tree(tokenize(text))
    assert parents == [-1, 0, 1]
    xy = ct.decode(parents, ["«", "ζ", "η", "»"])
    assert np.allclose(xy, [[0, 0], [0.5, np.sqrt(3) / 2], [1.5, np.sqrt(3) / 2]])
    # one entry missing or one too many: not valid; decode_prefix places what fits
    assert ct.decode(parents, ["«", "ζ", "»"]) is None
    assert ct.decode(parents, ["«", "ζ", "η", "η", "»"]) is None
    pxy, k = ct.decode_prefix(parents, ["«", "ζ", "»"])
    assert k == 2 and np.allclose(pxy[:2], xy[:2])
    # labels are not atoms; a fragment root has no parent
    _, parents = ct.parse_tree(tokenize("<cxsmi>C*<r>R1</r>.CC</cxsmi>"))
    assert parents == [-1, 0, -1, 2]


# ---------------------------------------------------------------------------
# Checks, layout and sources (RDKit)
# ---------------------------------------------------------------------------
def _hexane_ring_block():
    """Cyclohexane C1CCCCC1 as a regular hexagon: the block of a perfect drawing."""
    return "«" + "ζ" + "ζ" * 4 + "»"  # turn +60 degrees at every atom


def test_checks_keep_a_good_ring_and_drop_a_bad_atom():
    text = "<cxsmi>C1CCCCC1</cxsmi>"
    _, bonds, parents = ct.parse_graph_tree(tokenize(text))
    xy, k = ct.decode_prefix(parents, list(_hexane_ring_block()))
    assert k == 6
    assert coords.check_atoms(xy, k, bonds, parents, True) == [True] * 6
    bad = xy.copy()
    bad[3] = bad[2] + 3 * (bad[3] - bad[2])  # bond 2-3 three units long; atoms 4 and 5 hang from 3
    assert coords.check_atoms(bad, k, bonds, parents, True) == [True, True, True, False, False, False]
    clash = xy.copy()
    clash[4] = clash[1] + 0.05  # atom 4 on top of atom 1
    kept = coords.check_atoms(clash, k, bonds, parents, True)
    assert kept[:4] == [True] * 4 and not kept[4]
    # an invalid block (entries out of step): nothing after the first failing atom
    kept = coords.check_atoms(clash, k, bonds, parents, False)
    assert kept == [True] * 4 + [False, False]


def _xy(molblock):
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    return mol, mol.GetConformer().GetPositions()[:, :2]


def test_a_full_block_gives_image_coordinates():
    text = "<cxsmi>C1CCCCC1</cxsmi>"
    r = coords.build_result("C1CCCCC1", text, _hexane_ring_block(), text)
    assert r.coordinate_source == "image" and r.atom_sources == ("image",) * 6
    mol, xy = _xy(r.molblock)
    d = [np.hypot(*(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()])) for b in mol.GetBonds()]
    assert np.allclose(d, 1.5, atol=1e-3)  # scaled to the RDKit bond length
    assert "3D" not in r.molblock.splitlines()[1]


def test_a_partial_block_keeps_the_scaffold_and_rdkit_places_the_rest():
    text = "<cxsmi>C1CCCCC1CCO</cxsmi>"
    block = _hexane_ring_block()[:-1] + "»"  # the ring only: three entries missing
    _, parents = ct.parse_tree(tokenize(text))
    ring = ct.decode_prefix(parents, list(block))[0][:6] * 1.5
    r = coords.build_result("C1CCCCC1CCO", text, block, text)
    assert r.coordinate_source == "image + generated"
    assert r.atom_sources == ("image",) * 6 + ("generated",) * 3
    mol, xy = _xy(r.molblock)
    assert np.allclose(xy[:6], ring, atol=1e-3)  # the image atoms stay where the image put them
    assert mol.GetNumAtoms() == 9


def test_fewer_than_three_image_atoms_generate_everything():
    text = "<cxsmi>CCOCC</cxsmi>"
    r = coords.build_result("CCOCC", text, "«ζ»", text)
    assert r.coordinate_source == "generated" and r.atom_sources == ("generated",) * 5
    r = coords.build_result("CCOCC", text, "", text)  # no block at all
    assert r.coordinate_source == "generated"


def test_atoms_changed_by_post_processing_are_generated():
    # P2 writes the label atom *<r>OMe</r> out as O and C: those two atoms are new
    before = "<cxsmi>C1CCCCC1*<r>OMe</r></cxsmi>"
    after = "<cxsmi>C1CCCCC1O(C)</cxsmi>"
    block = "«" + "ζ" * 5 + "ζ" + "»"
    r = coords.build_result("C1CCCCC1O(C)", before, block, after)
    assert r.atom_sources == ("image",) * 6 + ("generated",) * 2
    assert r.coordinate_source == "image + generated"


def test_unreadable_prediction_gives_no_molblock():
    r = coords.build_result("CCCC(C", "<cxsmi>CCCC(C", "", "<cxsmi>CCCC(C")
    assert r == DecimerResult("CCCC(C", None, None, ())
    r = coords.build_result("C1CC", "<cxsmi>C1CC</cxsmi>", "«ζζ»", "<cxsmi>C1CC</cxsmi>")
    assert r.molblock is None and str(r) == "C1CC"


def test_labels_and_explicit_hydrogens_stay_in_the_molblock():
    text = "<cxsmi>[H]C(C)*<r>R1</r></cxsmi>"
    r = coords.build_result("[H]C(C)*", text, "", text)
    assert r.molblock.count("\n") > 5 and "R1" in r.molblock
    assert len(r.atom_sources) == 4  # the [H] atom is kept


def test_result_object():
    r = DecimerResult("CCO", None, None, ())
    assert str(r) == "CCO"
    with pytest.raises(Exception):
        r.smiles = "C"
    import DECIMER
    assert DECIMER.DecimerResult is DecimerResult


# ---------------------------------------------------------------------------
# predict_SMILES(..., coordinates=True) with a fake model
# ---------------------------------------------------------------------------
IMAGE = str(Path(__file__).resolve().parent / "caffeine.png")


class FakeV3(V3ModelBase):
    """A V3ModelBase with scripted texts and blocks per decode pass."""

    def __init__(self, passes, rules=()):
        self.folder = "fake"
        self.tokens = TOKENS
        self.vocab_size, self.block_first_id = V, B
        self.start_id, self.end_id, self.pad_id = 1, END, 0
        self.max_steps = 512
        self.config = {"postprocess": list(rules)}
        self.passes = passes  # [(text, block)]
        self.calls = []

    def predict_text(self, model_input):
        self.calls.append("plain")
        return self.passes[min(len(self.calls), len(self.passes)) - 1][0], False

    def read(self, model_input):
        from DECIMER.v3.model import Reading
        return Reading(*self.predict_text(model_input), least_sure=0.9, mean_logp=-0.1)

    def decode_with_block(self, model_input):
        from DECIMER.v3.model import BlockDecode
        self.calls.append("block")
        text, block = self.passes[min(len(self.calls), len(self.passes)) - 1]
        return BlockDecode(ids=(), text=text, cut_off=False, block=block, forced=True,
                           force_pos=0, closed=True, n_off=0, p_open=0.0, least_sure=0.9,
                           mean_logp=-0.1)


@pytest.fixture
def fake(monkeypatch):
    import DECIMER.decimer as decimer_module
    holder = {}

    def install(name, model):
        monkeypatch.setitem(decimer_module._lazy_loaders, name, lambda: model)
        vars(decimer_module).pop(name, None)
        holder[name] = model
        return model

    yield install
    for name in holder:
        vars(decimer_module).pop(name, None)


def test_coordinates_true_returns_a_result_with_the_default_string(fake):
    m = fake("DECIMER_3", FakeV3([("<cxsmi>C1CCCCC1*<r>R1</r></cxsmi>", _hexane_ring_block())]))
    r = predict_SMILES(IMAGE, coordinates=True)
    assert isinstance(r, DecimerResult)
    assert r.smiles == predict_SMILES(IMAGE) == "C1CCCCC1*"
    assert predict_SMILES(IMAGE, coordinates=True, output="cxsmiles").smiles == \
        predict_SMILES(IMAGE, output="cxsmiles") == "C1CCCCC1* |$;;;;;;R1$|"
    assert r.coordinate_source == "image + generated" and len(r.atom_sources) == 7
    assert m.calls == ["block", "plain", "block", "plain"]  # the default path never decodes a block


@pytest.mark.parametrize("second_look, calls", [
    (False, ["block", "block"]),
    (True, ["block", "plain", "block"]),  # the kept picture is decoded again, with its block
])
def test_hybrid_rule_c_takes_the_block_of_the_pass_it_keeps(fake, second_look, calls):
    trim = ("<cxsmi>CC=CC</cxsmi>", "")
    dec = ("<cxsmi>C/C=C/C</cxsmi>", "«ζηζ»")
    m = fake("DECIMER_3", FakeV3([trim, dec], rules=("hybrid_c",)))
    r = predict_SMILES(IMAGE, coordinates=True, second_look=second_look)
    assert r.smiles == "C/C=C/C" and r.coordinate_source == "image"
    assert m.calls == calls


def test_coordinates_need_decimer_3(fake):
    m = fake("DECIMER_3", FakeV3([("<cxsmi>CO</cxsmi>", "")]))
    for kw in ({"model": "v2"}, {"confidence": True}, {"backend": "tf"},
               {"model": "v2", "backend": "tf"}):
        with pytest.raises(ValueError, match="coordinates=True"):
            predict_SMILES(IMAGE, coordinates=True, **kw)
    assert m.calls == []


def test_a_cut_off_prediction_warns_and_gives_no_molblock(fake):
    m = fake("DECIMER_3", FakeV3([("<cxsmi>CCCC(C", "")]))
    m.decode_with_block = lambda x: __import__("DECIMER.v3.model", fromlist=["BlockDecode"]).BlockDecode(
        (), "<cxsmi>CCCC(C", True, "", False, -1, False, 0, 0.0)
    with pytest.warns(UserWarning, match="maximum output length"):
        r = predict_SMILES(IMAGE, coordinates=True)
    assert r.smiles == "CCCC(C" and r.molblock is None and r.coordinate_source is None


def test_command_line_prints_the_molblock(fake, monkeypatch, capsys):
    import DECIMER.decimer as decimer_module
    fake("DECIMER_3", FakeV3([("<cxsmi>C1CCCCC1</cxsmi>", _hexane_ring_block())]))
    monkeypatch.setattr(sys, "argv", ["decimer", IMAGE, "--coordinates"])
    decimer_module.main()
    out = capsys.readouterr().out
    assert out.rstrip().endswith("M  END") and "V2000" in out
    monkeypatch.setattr(sys, "argv", ["decimer", IMAGE])
    decimer_module.main()
    assert capsys.readouterr().out == "C1CCCCC1\n"


# ---------------------------------------------------------------------------
# The real models (DECIMER_MODEL_DIR or the download)
# ---------------------------------------------------------------------------
@pytest.mark.model
@pytest.mark.parametrize("model", ["v3", "v3-nc"])
def test_caffeine_coordinates(model):
    from DECIMER import decimer as decimer_module
    from DECIMER.v3 import prep
    x = prep.to_model_input(prep.trim_image(IMAGE))
    onnx = decimer_module._lazy(decimer_module._v3_name(model, "onnx"))
    a = onnx.decode_with_block(x)
    assert a.block and a.closed and a.text == onnx.predict_text(x)[0]
    r = predict_SMILES(IMAGE, model=model, coordinates=True)
    assert r.smiles == predict_SMILES(IMAGE, model=model) == "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    assert r.coordinate_source == "image" and len(r.atom_sources) == 14


@pytest.mark.model
@pytest.mark.parametrize("model", ["v3", "v3-nc"])
def test_caffeine_coordinates_are_the_same_on_both_backends(model):
    pytest.importorskip("torch")
    from DECIMER import decimer as decimer_module
    from DECIMER.v3 import prep
    x = prep.to_model_input(prep.trim_image(IMAGE))
    onnx = decimer_module._lazy(decimer_module._v3_name(model, "onnx"))
    torch_ = decimer_module._lazy(decimer_module._v3_name(model, "torch"))
    assert onnx.decode_with_block(x).ids == torch_.decode_with_block(x).ids
    assert predict_SMILES(IMAGE, model=model, coordinates=True) == \
        predict_SMILES(IMAGE, model=model, coordinates=True, backend="torch")


def test_command_line_without_a_molblock_exits_with_status_1(fake, monkeypatch, capsys):
    import DECIMER.decimer as decimer_module
    fake("DECIMER_3", FakeV3([("<cxsmi>C1CC</cxsmi>", "")]))
    monkeypatch.setattr(sys, "argv", ["decimer", IMAGE, "--coordinates"])
    with pytest.raises(SystemExit) as stop:
        decimer_module.main()
    assert stop.value.code == 1
    out = capsys.readouterr()
    assert out.out == "" and "C1CC" in out.err


def _clean_layout(r):
    """No generated atom closer than 0.3 bond lengths to another atom, and no bond of a
    generated atom crossing another bond."""
    mol, xy = _xy(r.molblock)
    gen = {i for i, s in enumerate(r.atom_sources) if s == "generated"}
    return not coords._clashes(mol, xy, gen)


def test_a_generated_atom_on_top_of_an_image_atom_is_laid_out_again():
    # real model outputs (dev rows of the coordinate study). Here, with the image atoms
    # that pass the checks fixed, RDKit puts a generated atom on an image atom; the image
    # atoms involved and their ring systems are laid out by RDKit as well, and the layout
    # comes out clean with most image atoms kept
    text = "<cxsmi>CC1=CC(=CC=C1)C2=NC3=C(CC4=C(C=NC(=C4O3)C)CO)C(=N2)SCC5=C(C=CC=C5)Cl</cxsmi>"
    block = "\u00ab\u03d9\u0431\u044d" + "".join(
        {"h": "\u03b7", "z": "\u03b6"}[c] for c in "hzzzzhhzzhhzhhhhzzzhzzhhzhhzzzzh") + "\u00bb"
    _, parents = ct.parse_tree(tokenize(text))
    _, bonds, _ = ct.parse_graph_tree(tokenize(text))
    xy, k = ct.decode_prefix(parents, list(block))
    kept = coords.check_atoms(xy, k, bonds, parents, True)
    r = coords.build_result("x", text, block, text)
    assert r.coordinate_source == "image + generated" and _clean_layout(r)
    assert 3 <= r.atom_sources.count("image") < sum(kept)  # some image atoms were given up


def test_a_layout_that_stays_unclean_is_generated():
    # another dev row: after three rounds the layout around the fixed atoms still has a
    # generated atom on another atom, and RDKit's own layout is clean: that one is used
    text = ("<cxsmi>CN1CCC2=C([C@@H]1CC3=CC(=C(C=C3)OC)C4=CC(=CC=C4O)C=O)C(=C(C(=C2)OC)O)"
            "OC5=CC6=C(CCN(C)C6=O)C=C5OC</cxsmi>")
    block = ("\u00ab\u03d9\u0431\u0438\u03b6\u03b7\u03b7\u03b7\u03b7\u03b6\u03b7\u03b6\u03b7\u03b7\u03b7"
             "\u03b7\u03b6\u03b7\u03b6\u03b7\u03b6\u03b6\u03b6\u03b6\u03b7\u03b7\u03b6\u03b6\u03b6\u03b6"
             "\u03b7\u03b6\u03b7\u03b7\u03b6\u03b6\u03b7\u03b7\u03b6\u03b6\u03b6\u03b7\u03b6\u03b7\u03b7"
             "\u03b6\u03b6\u03b7\u03b7\u00bb")
    r = coords.build_result("x", text, block, text)
    assert r.coordinate_source == "generated" and _clean_layout(r)


def test_a_crowded_structure_left_to_rdkit_has_no_overlapping_rings():
    # 2,2',6,6'-tetraphenylbiphenyl from the input image of Steinbeck-Lab/DECIMER.ai#5, as
    # decimer 3.0.0 read it (DECIMER.ai#24). The middle bond is drawn 3.2 bond lengths long, so
    # the far half fails the checks; the layout around the near half clashes, and all atoms are
    # left to RDKit. RDKit's default layout puts two phenyl rings on top of each other
    text = "<cxsmi>C1=CC=C(C=C1)C2=C(C(=CC=C2)C3=CC=CC=C3)C4=C(C=CC=C4C5=CC=CC=C5)C6=CC=CC=C6</cxsmi>"
    block = ("\xab\u03d9\u0449\u044b\u03b6\u03b6\u03b6\u03b6\u03b7\u03b4\u03b7\u03b7\u03b7\u03b7\u03b4"
             "\u03b6\u03b7\u03b7\u03b7\u03b7\u03b6\u03db\u0451\u0451\u03d9\u043b\u0439\u03b6\u03b6\u03b6"
             "\u03b6\u03d9\u0438\u044e\u03b6\u03b7\u03b7\u03b7\u03b7\u03b7\u03b6\u03b7\u03b7\u03b7\u03b7\xbb")
    r = coords.build_result("x", text, block, text)
    assert r.coordinate_source == "generated" and _clean_layout(r)
    mol, xy = _xy(r.molblock)
    d = [np.hypot(*(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()])) for b in mol.GetBonds()]
    assert np.median(d) == pytest.approx(coords.RDKIT_BOND, abs=1e-3)


def test_a_clean_rdkit_layout_is_rdkits_default_layout():
    # the fallback layout only changes when RDKit's default layout clashes
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    text = "<cxsmi>CN1C=NC2=C1C(=O)N(C(=O)N2C)C</cxsmi>"
    r = coords.build_result("x", text, "", text)
    mol = coords.record_mol(text)
    rdDepictor.Compute2DCoords(mol)
    assert r.coordinate_source == "generated" and r.molblock == Chem.MolToMolBlock(mol)
