"""DECIMER 3 prediction: preprocessing, model, hybrid rule C, post-fix rules, output.

The steps repeat the DECIMER 3 benchmark pipeline ("hybC_p2" and, if the model lists
it, "m7"):
1. trim preprocessing -> model -> record text
2. hybrid rule C (only if the trim prediction needs it: about 3-9 % of the images):
   the DECIMER 2 style preprocessing -> model -> choose() keeps one of the two.
   With second_look=True (the default), the second look (DECIMER.v3.looks) does this step:
   it also reads the picture without a caption, and two more pictures when the model is not
   sure. second_look=False is the pipeline of decimer 3.0.
3. P2: abbreviation labels written out as atoms; m7: the m7 post-fix rules
4. the record as plain SMILES (default) or as CXSMILES

predict_with_coordinates() runs the same steps with the coordinate decode and adds the
2D atom coordinates (DECIMER.v3.coords).

The rules a model uses are listed in its decimer3.json ("postprocess"; the m7 rules
in "m7_rules", default all of postfix_m7.ORDER).
"""
import re
from typing import Callable, Tuple

import numpy as np

from DECIMER.result import DecimerResult
from DECIMER.v3 import prep
from DECIMER.v3.coords import build_result
from DECIMER.v3.hybrid import choose, needs_second_pass
from DECIMER.v3.looks import look
from DECIMER.v3.model import Reading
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


def _rules(model, postprocess: bool):
    """(rules, m7 rules) of a model; an unknown rule is an error."""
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
    return rules, m7_rules


def _hybrid_c(decode, image, first):
    """Hybrid rule C on a decode result whose record text is first[0]: the result of the
    second (DECIMER 2 style) pass if choose() takes it, else first."""
    try:
        if needs_second_pass(first[0]):
            second = decode(prep.to_model_input(prep.dec_image(image)))
            if choose(first[0], second[0]) == "dec":
                return second
    except Exception:
        pass  # as for the other rules: a failing rule keeps the trim prediction
    return first


def _text_rules(text: str, rules, m7_rules) -> str:
    """The post-fix rules on the record text (after hybrid rule C)."""
    if "p2" in rules:
        text = _keep_on_error(expand_abbrev, text)
    if "m7" in rules:
        text = _keep_on_error(lambda t: apply_rules(t, m7_rules), text)
    return text


def _looks_again(rules, second_look: bool) -> bool:
    """The second look extends hybrid rule C: only for a model that lists the rule."""
    return second_look and "hybrid_c" in rules


def predict(model, image, trimmed: np.ndarray, postprocess: bool = True,
            output: str = "smiles", second_look: bool = True) -> Tuple[str, bool]:
    """(SMILES or CXSMILES, cut_off) for one image.

    image: the original input (path, numpy array or Pillow image), needed for the
    second preprocessing of rule C. trimmed: prep.trim_image(image), made by the
    caller (so that an unreadable image fails before any model is loaded).
    second_look: read the image again when one reading may not be enough (DECIMER.v3.looks).
    """
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}, not {output!r}")
    rules, m7_rules = _rules(model, postprocess)
    if _looks_again(rules, second_look):
        def read(picture):
            return model.read(prep.to_model_input(picture))

        kept, _ = look(read, image, trimmed, read(trimmed))
        text, cut_off = kept.text, kept.cut_off
    else:
        text, cut_off = model.predict_text(prep.to_model_input(trimmed))
        if "hybrid_c" in rules:
            text, cut_off = _hybrid_c(model.predict_text, image, (text, cut_off))
    text = _text_rules(text, rules, m7_rules)
    return to_output(text, output), cut_off


def predict_with_coordinates(model, image, trimmed: np.ndarray, postprocess: bool = True,
                             output: str = "smiles",
                             second_look: bool = True) -> Tuple[DecimerResult, bool]:
    """(DecimerResult, cut_off) for one image: predict() with the coordinate decode
    (model.decode_with_block). The text part of that decode is the plain greedy one, so
    result.smiles and cut_off are those of predict() with the same arguments; the
    coordinates come from the block of the picture that was kept (DECIMER.v3.coords). In a
    second look only the first and the kept picture are decoded with their block."""
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}, not {output!r}")
    rules, m7_rules = _rules(model, postprocess)

    def decode(model_input):
        bd = model.decode_with_block(model_input)
        return bd.text, bd.cut_off, bd

    text, cut_off, bd = decode(prep.to_model_input(trimmed))
    if _looks_again(rules, second_look):
        first = Reading(text, cut_off, bd.least_sure, bd.mean_logp)
        kept, picture = look(lambda p: model.read(prep.to_model_input(p)), image, trimmed, first)
        if kept is not first:
            text, cut_off, bd = decode(prep.to_model_input(picture))
    elif "hybrid_c" in rules:
        text, cut_off, bd = _hybrid_c(decode, image, (text, cut_off, bd))
    final = _text_rules(text, rules, m7_rules)
    smiles = to_output(final, output)
    return build_result(smiles, text, bd.block, final), cut_off
