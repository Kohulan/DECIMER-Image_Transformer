"""DECIMER 3 prediction: preprocessing, model, hybrid rule C, post-fix rules, output.

The steps repeat the DECIMER 3 benchmark pipeline ("hybC_p2" and, if the model lists
it, "m7"):
1. trim preprocessing -> model -> record text
2. hybrid rule C (only if the trim prediction needs it: about 3-9 % of the images):
   the DECIMER 2 style preprocessing -> model -> choose() keeps one of the two
3. P2: abbreviation labels written out as atoms; m7: the m7 post-fix rules
4. the record as plain SMILES (default) or as CXSMILES

The rules a model uses are listed in its decimer3.json ("postprocess"; the m7 rules
in "m7_rules", default all of postfix_m7.ORDER).
"""
import re
from typing import Callable, Tuple

import numpy as np

from DECIMER.v3 import prep
from DECIMER.v3.hybrid import choose, needs_second_pass
from DECIMER.v3.postfix_m7 import ORDER, apply_rules
from DECIMER.v3.postfix_rules import expand_abbrev
from DECIMER.v3.record import RecordError, to_cxsmiles

OUTPUTS = ("smiles", "cxsmiles")
KNOWN_RULES = ("hybrid_c", "p2", "m7")
_LABEL = re.compile(r"<r>[^<]*</r>")


def _keep_on_error(rule: Callable[[str], str], text: str) -> str:
    """Apply one rule; a record that makes the rule fail keeps its text (as in the
    benchmark scripts apply_rules.py and apply_m7.py)."""
    try:
        return rule(text)
    except Exception:
        return text


def to_output(text: str, output: str = "smiles") -> str:
    """Record text -> CXSMILES, or plain SMILES (the CXSMILES without its |...| fields;
    R-group atoms stay as *). A malformed record (for example a cut-off prediction) is
    returned as its SMILES part, as well as it can be read."""
    try:
        cx, _ = to_cxsmiles(text)
    except RecordError:
        body = text
        if body.startswith("<cxsmi>"):
            body = body[len("<cxsmi>"):]
        body = body.split("</cxsmi>")[0]
        body = _LABEL.sub("", body)
        return body.split("|")[0].strip() if output == "smiles" else body
    return cx.split(" |")[0] if output == "smiles" else cx


def predict(model, image, trimmed: np.ndarray, postprocess: bool = True,
            output: str = "smiles") -> Tuple[str, bool]:
    """(SMILES or CXSMILES, cut_off) for one image.

    image: the original input (path, numpy array or Pillow image), needed for the
    second preprocessing of rule C. trimmed: prep.trim_image(image), made by the
    caller (so that an unreadable image fails before any model is loaded).
    """
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}, not {output!r}")
    rules = model.postprocess_rules if postprocess else ()
    m7_rules = None
    if postprocess:
        # A rule this package does not know (a typo, or a model newer than the
        # package) would otherwise be skipped without a word.
        unknown = [r for r in rules if r not in KNOWN_RULES]
        if unknown:
            raise ValueError(f"the model lists post-processing rules {unknown} that "
                             f"this version of decimer does not know ({KNOWN_RULES})")
        if "m7" in rules:
            m7_rules = getattr(model, "m7_rules", None)
            m7_rules = ORDER if m7_rules is None else m7_rules
            unknown = [r for r in m7_rules if r not in ORDER]
            if unknown:
                raise ValueError(f"the model lists m7 rules {unknown} that this "
                                 f"version of decimer does not know ({ORDER})")
    text, cut_off = model.predict_text(prep.to_model_input(trimmed))
    if "hybrid_c" in rules:
        try:
            if needs_second_pass(text):
                dec_text, dec_cut_off = model.predict_text(
                    prep.to_model_input(prep.dec_image(image)))
                if choose(text, dec_text) == "dec":
                    text, cut_off = dec_text, dec_cut_off
        except Exception:
            pass  # as for the other rules: a failing rule keeps the trim prediction
    if "p2" in rules:
        text = _keep_on_error(expand_abbrev, text)
    if "m7" in rules:
        text = _keep_on_error(lambda t: apply_rules(t, m7_rules), text)
    return to_output(text, output), cut_off
