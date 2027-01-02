"""The second look of DECIMER 3 (predict_SMILES second_look=True): captions, dark backgrounds,
the rules that pick one reading, and which pictures the model is given. Offline, fake models."""
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("rdkit")

import DECIMER.decimer as decimer_module  # noqa: E402
from DECIMER import predict_SMILES  # noqa: E402
from DECIMER.v3 import prep  # noqa: E402
from DECIMER.v3.caption import without_captions  # noqa: E402
from DECIMER.v3.looks import SURE, pick_caption, vote  # noqa: E402
from DECIMER.v3.model import BlockDecode, Reading, V3ModelBase  # noqa: E402

CAFFEINE = str(Path(__file__).resolve().parent / "caffeine.png")


# --- drawings ------------------------------------------------------------------------------------

def _font(size):
    return ImageFont.load_default(size)


def _molecule(size=(700, 420), ink=0, paper=255):
    """A ring with an OH and an NH2: bonds as lines, atom labels as letters."""
    im = Image.new("L", size, paper)
    d = ImageDraw.Draw(im)
    ring = [(200 + 90 * math.cos(math.pi * k / 3 + math.pi / 6),
             210 + 90 * math.sin(math.pi * k / 3 + math.pi / 6)) for k in range(6)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        d.line([a, b], fill=ink, width=4)
    d.line([ring[5], (ring[5][0] + 62, ring[5][1] - 36)], fill=ink, width=4)
    d.text((ring[5][0] + 68, ring[5][1] - 58), "OH", fill=ink, font=_font(32))
    d.line([ring[2], (ring[2][0] - 50, ring[2][1] + 30)], fill=ink, width=4)
    d.text((ring[2][0] - 82, ring[2][1] + 20), "N", fill=ink, font=_font(32))
    return im


def _with(draw_more, **kwargs):
    im = _molecule(**kwargs)
    draw_more(ImageDraw.Draw(im))
    return np.asarray(im)


# --- captions ------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, at", [
    ("(CGM-1)", (480, 300)), ("12", (560, 40)), (". . . . (24)", (480, 200)),
    ("Compound 53", (250, 360)),
])
def test_a_caption_is_removed_and_the_drawing_is_not_touched(text, at):
    plain = np.asarray(_molecule())
    with_caption = _with(lambda d: d.text(at, text, fill=0, font=_font(30)))
    assert (with_caption != plain).any()
    assert np.array_equal(without_captions(with_caption), plain)


def test_a_drawing_without_a_caption_is_left_alone():
    assert without_captions(np.asarray(_molecule())) is None
    assert without_captions(np.full((60, 90), 255, np.uint8)) is None  # a blank image
    assert without_captions(prep.load_grey(CAFFEINE)) is None


def test_far_dust_alone_is_not_a_caption():
    assert without_captions(_with(lambda d: d.rectangle([600, 50, 602, 52], fill=0))) is None


def test_an_atom_drawn_apart_with_its_slanted_bond_stays():
    """'=O' next to the ring, not touching it: the slanted lines are a bond, not text."""
    def apart(d):
        d.line([(330, 290), (372, 314)], fill=0, width=4)
        d.line([(324, 300), (366, 324)], fill=0, width=4)
        d.text((380, 308), "O", fill=0, font=_font(32))
    assert without_captions(_with(apart)) is None


# --- backgrounds ---------------------------------------------------------------------------------

@pytest.mark.parametrize("paper, ink", [
    ((102, 102, 102), (0, 0, 0)), ((51, 51, 51), (0, 0, 0)), ((255, 230, 0), (0, 0, 0)),
    ((0, 40, 120), (255, 255, 255)), ((0, 0, 0), (255, 255, 255)),
    ((100, 100, 100), (255, 255, 255)),
])
def test_any_background_gives_the_picture_of_the_white_one(paper, ink):
    plain = np.asarray(_molecule()).astype(float)[..., None] / 255
    drawn = np.round(plain * np.array(paper) + (1 - plain) * np.array(ink)).astype(np.uint8)
    got, want = prep.trim_image(drawn), prep.trim_image(np.asarray(_molecule()))
    assert got.min() < 60  # not a blank picture
    assert np.abs(got.astype(int) - want.astype(int)).mean() < 1.0


def test_a_thin_drawing_on_a_dark_background_is_not_lost():
    """Less than 0.5 % ink: the lighter side is found from all pixels, not from a percentile."""
    im = Image.new("RGB", (1500, 1500), (0, 40, 120))
    ImageDraw.Draw(im).line([(300, 700), (900, 900)], fill=(255, 255, 255), width=3)
    assert prep.trim_image(np.asarray(im)).min() < 100


# --- the rules -----------------------------------------------------------------------------------

def _r(smiles, sure=0.9, mean=-0.11):
    return Reading(f"<cxsmi>{smiles}</cxsmi>", False, sure, mean)


@pytest.mark.parametrize("full, clean, kept", [
    (_r("c1ccccc1.*C", 0.5), _r("c1ccccc1"), "clean"),        # (CGM-1) read as *C
    (_r("c1ccccc1.BI", 0.56), _r("c1ccccc1"), "clean"),       # HB-1 read as BI
    (_r("c1ccccc1.Cl", 0.55), _r("c1ccccc1"), "full"),        # a salt part, not very sure
    (_r("c1ccccc1.I", 0.2), _r("c1ccccc1"), "clean"),         # (II) read as I: a guess
    (_r("c1ccccc1.CCC", 0.89), _r("c1ccccc1"), "full"),       # sure of the second molecule
    (_r("c1ccccc1.*C", 0.89), _r("c1ccccc1"), "clean"),       # never an open place from a caption
    (_r("CC(Cl)Br", 0.5), _r("CC(C)Br"), "clean"),
    (_r("ClB(Cl)CCBr", 0.5), _r("ClBCCBr"), "full"),          # the 'caption' was an atom of it
    (_r("C=CC(=O)Oc1ccccc1", 0.7), _r("C=*c1ccccc1"), "full"),
    (_r("c1ccccc1", 0.3), _r("c1ccccc", 0.9), "full"),        # clean cannot be read
    (_r("c1ccccc", 0.9), _r("c1ccccc1", 0.3), "clean"),
])
def test_which_reading_is_kept_when_there_was_a_caption(full, clean, kept):
    assert pick_caption(full, clean) is {"full": full, "clean": clean}[kept]


def test_the_majority_wins_and_a_tie_goes_to_the_surest():
    a, b, c = _r("CCO", mean=-0.3), _r("CCN", mean=-0.1), _r("OCC", mean=-0.2)
    assert vote([a, b, c]) is c  # CCO twice, its surer reading
    assert vote([a, b, _r("CCC", mean=-0.4)]) is b
    unreadable = _r("C1CC", mean=-0.01)
    assert vote([unreadable, a]) is a
    assert vote([unreadable, unreadable]) is unreadable


# --- which pictures the model reads --------------------------------------------------------------

class FakeV3(V3ModelBase):
    """Answers by what is in the picture: `answer(picture)` -> (smiles, least sure token)."""

    def __init__(self, answer, rules=("hybrid_c", "p2")):
        self.folder, self.config, self.max_steps = "fake", {"postprocess": list(rules)}, 512
        self.answer, self.seen, self.blocks = answer, [], 0

    def _reading(self, model_input):
        picture = np.round((model_input[..., 0] + 1) * 127.5).astype(np.uint8)
        self.seen.append(picture)
        smiles, sure = self.answer(picture)
        return Reading(f"<cxsmi>{smiles}</cxsmi>", False, sure, -0.1)

    def predict_text(self, model_input):
        r = self._reading(model_input)
        return r.text, r.cut_off

    def read(self, model_input):
        return self._reading(model_input)

    def decode_with_block(self, model_input):
        self.blocks += 1
        r = self._reading(model_input)
        return BlockDecode(ids=(), text=r.text, cut_off=False, block="", forced=False, force_pos=-1,
                           closed=False, n_off=0, p_open=0.0, least_sure=r.least_sure,
                           mean_logp=r.mean_logp)


@pytest.fixture
def use(monkeypatch):
    def install(answer, **kwargs):
        model = FakeV3(answer, **kwargs)
        monkeypatch.setitem(decimer_module._lazy_loaders, "DECIMER_3", lambda: model)
        vars(decimer_module).pop("DECIMER_3", None)
        return model
    yield install
    vars(decimer_module).pop("DECIMER_3", None)


CAPTIONED = _with(lambda d: d.text((480, 300), "(CGM-1)", fill=0, font=_font(30)))
CLEAN = prep.trim_image(np.asarray(_molecule()))


def test_a_sure_reading_without_a_caption_is_one_reading(use):
    model = use(lambda picture: ("CCO", 0.9))
    assert predict_SMILES(CAFFEINE) == "CCO"
    assert len(model.seen) == 1
    assert np.array_equal(model.seen[0], prep.trim_image(CAFFEINE))


def test_a_caption_gives_a_second_reading_without_it(use):
    model = use(lambda p: ("CCO", 0.9) if np.array_equal(p, CLEAN) else ("CCO.*C", 0.5))
    assert predict_SMILES(CAPTIONED) == "CCO"
    assert len(model.seen) == 2
    assert np.array_equal(model.seen[0], prep.trim_image(CAPTIONED))
    assert np.array_equal(model.seen[1], CLEAN)


def test_an_unsure_reading_is_put_to_the_vote_of_three(use):
    answers = iter([("CCN", SURE - 0.01), ("CCO", 0.9), ("CCO", 0.9)])
    model = use(lambda picture: next(answers))
    assert predict_SMILES(CAFFEINE) == "CCO"
    assert len(model.seen) == 3
    v2 = prep.dec_image(CAFFEINE)[..., 0]
    assert any(np.array_equal(p, v2) for p in model.seen[1:])
    small = [p for p in model.seen[1:] if not np.array_equal(p, v2)][0]
    assert (small < 128).any(axis=0).sum() < (model.seen[0] < 128).any(axis=0).sum()


def test_rule_c_still_runs_and_reuses_its_picture(use):
    answers = iter([("CC=CC", 0.9), ("C/C=C/C", 0.9)])
    model = use(lambda picture: next(answers))
    assert predict_SMILES(CAFFEINE) == "C/C=C/C"
    assert len(model.seen) == 2


@pytest.mark.parametrize("options", [{"second_look": False}, {"postprocess": False}])
def test_it_can_be_switched_off(use, options):
    model = use(lambda picture: ("CCO.*C", 0.3))
    assert predict_SMILES(CAPTIONED, **options) == "CCO.*C"
    assert len(model.seen) == 1


def test_a_model_without_rule_c_is_read_once(use):
    model = use(lambda picture: ("CCO", 0.3), rules=("p2",))
    assert predict_SMILES(CAPTIONED) == "CCO"
    assert len(model.seen) == 1


def test_a_failing_second_look_keeps_the_first_reading(use, monkeypatch):
    from DECIMER.v3 import looks

    def broken(grey):
        raise RuntimeError("boom")
    monkeypatch.setattr(looks, "without_captions", broken)
    use(lambda picture: ("CCO", 0.9))
    assert predict_SMILES(CAFFEINE) == "CCO"


def test_coordinates_give_the_same_smiles_and_the_block_of_the_kept_picture(use):
    answer = lambda p: ("CCO", 0.9) if np.array_equal(p, CLEAN) else ("CCO.*C", 0.5)  # noqa: E731
    model = use(answer)
    assert predict_SMILES(CAPTIONED, coordinates=True).smiles == predict_SMILES(CAPTIONED) == "CCO"
    assert model.blocks == 2  # the first picture, and the kept one
    model = use(lambda picture: ("CCO", 0.9))
    assert predict_SMILES(CAFFEINE, coordinates=True).smiles == "CCO"
    assert model.blocks == len(model.seen) == 1


def test_the_option_is_keyword_only_and_on_the_command_line(use, monkeypatch, capsys):
    with pytest.raises(TypeError):
        predict_SMILES(CAFFEINE, False, False, True)
    model = use(lambda picture: ("CCO", 0.3))
    monkeypatch.setattr("sys.argv", ["decimer", CAFFEINE, "--no-second-look"])
    decimer_module.main()
    assert capsys.readouterr().out.strip() == "CCO" and len(model.seen) == 1


# --- the confidence of a reading -----------------------------------------------------------------

class _Scripted(V3ModelBase):
    """Logits by position, no model files (vocabulary: pad, start, end, <cxsmi>, </cxsmi>, C, O,
    then the block tokens « » α)."""

    def __init__(self, rows):
        self.folder, self.rows = "fake", np.asarray(rows, np.float32)
        self.tokens = ["<pad>", "<start>", "<end>", "<cxsmi>", "</cxsmi>", "C", "O", "«", "»", "α"]
        self.vocab_size, self.block_first_id = 10, 7
        self.start_id, self.end_id, self.pad_id, self.max_steps = 1, 2, 0, 12

    def step_function(self, model_input):
        return lambda token, pos: self.rows[min(pos, len(self.rows) - 1)]


def _rows(ids, gaps):
    """Per step: the chosen id is `gap` above the other ids (9 of them, at 0)."""
    rows = np.zeros((len(ids), 10), np.float32)
    for row, i, gap in zip(rows, ids, gaps):
        row[i] = gap
    return rows


def test_read_gives_the_text_and_how_sure_the_model_is():
    p = [math.exp(g) / (math.exp(g) + 9) for g in (9, 5, 2, 9, 9)]
    r = _Scripted(_rows([3, 5, 6, 4, 2], (9, 5, 2, 9, 9))).read(None)
    assert (r.text, r.cut_off) == ("<cxsmi>CO</cxsmi>", False)
    assert r.least_sure == pytest.approx(min(p), rel=1e-5)
    assert r.mean_logp == pytest.approx(sum(map(math.log, p)) / 5, rel=1e-5)


def test_the_block_decode_is_as_sure_as_the_plain_one():
    """The steps of the forced coordinate block do not count."""
    model = _Scripted(_rows([3, 5, 6, 4, 2, 9, 8], (9, 5, 2, 9, 7, 1, 1)))
    plain, block = model.read(None), model.decode_with_block(None)
    assert block.forced and block.text == plain.text
    assert block.least_sure == pytest.approx(plain.least_sure)
    assert block.mean_logp == pytest.approx(plain.mean_logp)
