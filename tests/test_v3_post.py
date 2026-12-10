"""DECIMER 3 preprocessing and post-processing (copied from DECIMER_V3), offline.

The examples are real predictions of the cluster benchmark runs, with the output the
original code wrote there (P2 from the 853k hybC_p2 run, m7 from the OPEN 90 m7all run).
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit")

from DECIMER import pre_process  # noqa: E402
from DECIMER.v3 import prep  # noqa: E402
from DECIMER.v3.hybrid import choose, needs_second_pass  # noqa: E402
from DECIMER.v3.postfix_m7 import ORDER, apply_rules  # noqa: E402
from DECIMER.v3.postfix_rules import expand_abbrev  # noqa: E402

CAFFEINE = str(Path(__file__).resolve().parent / "caffeine.png")


@pytest.mark.parametrize("before, after", [
    ("<cxsmi>C(CC(S)S)COC1(OS1)*<r>NH2</r>.C(CC(S)S)CS</cxsmi>",
     "<cxsmi>C(CC(S)S)COC1(OS1)N.C(CC(S)S)CS</cxsmi>"),
    ("<cxsmi>COC(=O)C1=C(C(=C(C(=N1)C2=C(C3=C(C=C2)C=CN3*<r>SiPr</r>)F)F)N)Cl</cxsmi>",
     "<cxsmi>COC(=O)C1=C(C(=C(C(=N1)C2=C(C3=C(C=C2)C=CN3S(C(C)C))F)F)N)Cl</cxsmi>"),
    ("<cxsmi>CN(C1=CC2=C(C=CC=C2)C=C1)*<r>C2H5</r></cxsmi>",
     "<cxsmi>CN(C1=CC2=C(C=CC=C2)C=C1)C(C)</cxsmi>"),
])
def test_p2_expands_abbreviations_like_the_original(before, after):
    # The C2H5 case needs the canonical check that imports a helper inside a function.
    assert expand_abbrev(before) == after


@pytest.mark.parametrize("before, after", [
    ("<cxsmi>CC(C)(C)OC(=O)N1CC[C](CC1)C2=NC(=CS2)C=O</cxsmi>",
     "<cxsmi>CC(C)(C)OC(=O)N1CC[CH](CC1)C2=NC(=CS2)C=O</cxsmi>"),
    ("<cxsmi>CC1=CC=C(C=C1)C2=C(C(=O)[Pb])N3C=CC=CC3=C2C</cxsmi>",
     "<cxsmi>CC1=CC=C(C=C1)C2=C(C(=O)C4=CC=CC=C4)N3C=CC=CC3=C2C</cxsmi>"),
])
def test_m7_rules_like_the_original(before, after):
    assert apply_rules(before, ORDER) == after


def test_hybrid_rule_c():
    plain = "<cxsmi>CC=CC</cxsmi>"  # a double bond that could carry E/Z, unmarked
    marked = "<cxsmi>C/C=C/C</cxsmi>"
    assert needs_second_pass(plain)
    assert not needs_second_pass(marked)
    assert needs_second_pass("<cxsmi>C1CC</cxsmi>")  # unreadable
    assert choose(plain, marked) == "dec"
    assert choose(plain, "<cxsmi>CCCC</cxsmi>") == "trim"  # a different molecule
    assert choose("<cxsmi>C1CC</cxsmi>", marked) == "dec"


def test_trim_image_fills_the_frame_and_keeps_a_blank_image_blank():
    out = prep.trim_image(CAFFEINE)
    assert out.shape == (512, 512) and out.dtype == np.uint8
    assert out.min() < 100 and out[0].min() == 255  # ink, and a white margin row
    blank = prep.trim_image(np.full((50, 80, 3), 255, np.uint8))
    assert (blank == 255).all()


def test_dec_image_is_the_v2_preprocessing_before_normalization():
    model_input = pre_process.decode_image(CAFFEINE)  # normalized float32
    dec = prep.dec_image(CAFFEINE)  # uint8, rounded
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    back = (model_input * std + mean) * 255.0
    assert np.abs(back - dec).max() <= 0.5 + 1e-3


def test_to_model_input_range():
    x = prep.to_model_input(np.array([[0, 255]], np.uint8))
    assert x.shape == (1, 2, 3) and x.dtype == np.float32
    assert x[0, 0, 0] == -1.0 and x[0, 1, 0] == 1.0


def test_m7_rules_from_the_model_config():
    """decimer3.json "m7_rules" picks the rules: R5 ([C] -> [CH]) is not in m7fix."""
    import numpy as np
    from types import SimpleNamespace
    from DECIMER.v3 import pipeline

    def run(text, m7_rules):
        model = SimpleNamespace(postprocess_rules=("m7",), m7_rules=m7_rules,
                                predict_text=lambda x: (text, False))
        return pipeline.predict(model, None, np.full((10, 10), 255, np.uint8),
                                output="cxsmiles")[0]

    radical = "<cxsmi>CC(C)(C)OC(=O)N1CC[C](CC1)C2=NC(=CS2)C=O</cxsmi>"
    m7fix = ("R1a", "R1b", "R1c", "R2", "R3")
    assert "[CH]" in run(radical, None)            # no list: all rules, R5 included
    assert "[C]" in run(radical, m7fix)
    lead = "<cxsmi>CC1=CC=C(C=C1)C2=C(C(=O)[Pb])N3C=CC=CC3=C2C</cxsmi>"
    assert "Pb" not in run(lead, m7fix)            # R1a is in m7fix


@pytest.mark.parametrize("rules, m7_rules", [(("hybridc",), None), (("m7",), ("R9",))])
def test_unknown_rules_in_the_model_config_raise(rules, m7_rules):
    """A rule name this package does not know is an error, not silently skipped."""
    from types import SimpleNamespace
    from DECIMER.v3 import pipeline

    model = SimpleNamespace(postprocess_rules=rules, m7_rules=m7_rules,
                            predict_text=lambda x: ("<cxsmi>CC</cxsmi>", False))
    with pytest.raises(ValueError, match="does not know"):
        pipeline.predict(model, None, np.full((10, 10), 255, np.uint8))
    # postprocess=False does not read the rules
    assert pipeline.predict(model, None, np.full((10, 10), 255, np.uint8),
                            postprocess=False) == ("CC", False)
