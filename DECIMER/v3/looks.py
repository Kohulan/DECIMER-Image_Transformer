"""The second look: read the image again when one reading may not be enough, and pick one.

1. The trim picture is read, as before.
2. If text stands apart from the drawing (DECIMER.v3.caption), the picture is read once more
   without it, and pick_caption() keeps one of the two readings.
3. If the least sure token of that reading has a probability below SURE, or RDKit cannot read
   it, two more pictures are read: the DECIMER 2 preprocessing, and the drawing at a smaller
   size (each also without the caption, if there is one). The three readings vote.
4. Hybrid rule C (DECIMER.v3.hybrid) as before.

Most printed structures are still read once. The rules were chosen on one half of the OCSR
benchmark sets and checked once on the other half; they compare molecules with RDKit and use
the model's own probabilities, never the known answer.
"""
from __future__ import annotations

import functools
import logging
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from rdkit import Chem

from DECIMER.v3 import prep
from DECIMER.v3.caption import without_captions
from DECIMER.v3.hybrid import _canon, _clean, choose, needs_second_pass
from DECIMER.v3.model import Reading
from DECIMER.v3.postfix_rules import expand_abbrev
from DECIMER.v3.record import RecordError, to_cxsmiles

log = logging.getLogger(__name__)

SURE = 0.85  # the least sure token of a reading that needs no second look (at most about 0.9)
SURE_OF_A_PART = 0.86  # a part only the whole picture has is kept from here on
SALT_PART = 0.5  # the same for a known salt part, acid or solvent
SMALLER = 0.18  # the margin of the smaller drawing (prep.MARGIN is 0.05)
_BRACKET = re.compile(r"\[[^\]]*\]")

# Small parts that are really drawn next to a molecule (canonical SMILES).
SALT_PARTS = {Chem.CanonSmiles(s) for s in """
    Cl Br I F [Cl-] [Br-] [I-] [F-] [Na+] [K+] [Li+] [Cs+] [Ag+] [NH4+] [Ca+2] [Mg+2] [Zn+2]
    [Cu+2] [Na] [K] [Li] [NaH] [KH] [LiH] [OH-] O N C O=S(=O)(O)O O=S(=O)([O-])[O-]
    O=S(=O)([O-])O OP(=O)(O)O O=[N+]([O-])O O=[N+]([O-])[O-] O=C(O)C(F)(F)F O=C([O-])C(F)(F)F
    CC(=O)O CC(=O)[O-] O=CO O=C[O-] F[B-](F)(F)F F[P-](F)(F)(F)(F)F
    [O-][Cl+3]([O-])([O-])[O-] O=Cl(=O)(=O)[O-] O=Cl(=O)(=O)O CS(=O)(=O)O CS(=O)(=O)[O-]
    O=S(=O)(O)C(F)(F)F O=S(=O)([O-])C(F)(F)F Cc1ccc(S(=O)(=O)O)cc1 Cc1ccc(S(=O)(=O)[O-])cc1
    O=C(O)C(=O)O O=C(O)C=CC(=O)O O=C(O)CCC(=O)O O=C(O)C(O)C(O)C(=O)O
    O=C(O)CC(O)(CC(=O)O)C(=O)O CO CCO CC(C)=O C1CCOC1 ClCCl CN(C)C=O CS(C)=O CC#N CCN(CC)CC
    """.split()}


# --- what a reading says --------------------------------------------------------------------------

@functools.lru_cache(maxsize=256)
def _molecule(text: str) -> Optional[Chem.Mol]:
    """The molecule of a record text with its abbreviations written out (rule P2); R-group
    atoms of any label are equal. None if RDKit cannot read it."""
    try:
        text = expand_abbrev(text)
    except Exception:
        pass
    try:
        cxsmiles, _ = to_cxsmiles(text)
    except RecordError:
        return None
    try:
        mol = Chem.MolFromSmiles(cxsmiles)
        if mol is None:  # [R'] and other placeholders RDKit does not know: an open place
            mol = Chem.MolFromSmiles(_BRACKET.sub(
                lambda m: m.group(0) if Chem.MolFromSmiles(m.group(0)) is not None else "*",
                cxsmiles))
        return _clean(mol)
    except Exception:
        return None


def _same(text: str) -> Optional[str]:
    """Equal for two texts of the same molecule (stereo included); None if unreadable."""
    mol = _molecule(text)
    return None if mol is None else _canon(mol, True)


def _parts(text: str) -> Tuple[str, ...]:
    """The separate molecules of a reading, without stereo; () if unreadable."""
    mol = _molecule(text)
    return () if mol is None else tuple(sorted(_canon(mol, False).split(".")))


def _elements(text: str) -> List[str]:
    mol = _molecule(text)
    return [] if mol is None else sorted(a.GetSymbol() for a in mol.GetAtoms())


def _rest(whole: Sequence[str], part: Sequence[str]) -> Optional[List[str]]:
    """`whole` without the items of `part`, or None if `part` is not contained in it."""
    rest = list(whole)
    for item in part:
        if item not in rest:
            return None
        rest.remove(item)
    return rest


# --- the rules ------------------------------------------------------------------------------------

def pick_caption(full: Reading, clean: Reading) -> Reading:
    """One of two readings: of the whole picture, and of the picture without the separate
    text. `clean` is kept, except when
    - it cannot be read, or has an open place (*) that `full` does not have;
    - `full` is `clean` and other parts, and the model is sure of `full` (a misread caption
      makes it unsure) or the parts are known salt parts;
    - `full` is one molecule with all atoms of `clean` and a few more: the text was a part of
      the molecule."""
    f, c = _parts(full.text), _parts(clean.text)
    if not c:
        return full if f else clean
    if not f or f == c:
        return clean
    if any("*" in part for part in c) and not any("*" in part for part in f):
        return full
    extra = _rest(f, c)
    if extra:
        if full.least_sure >= SURE_OF_A_PART and not any("*" in part for part in extra):
            return full
        if full.least_sure >= SALT_PART and all(part in SALT_PARTS for part in extra):
            return full
        return clean
    if len(f) == len(c) == 1:
        more, fewer = _elements(full.text), _elements(clean.text)
        if more and fewer and len(more) > len(fewer) and "*" not in more:
            rest = _rest(more, fewer)
            if rest and len(rest) <= 6 and full.least_sure >= 0.4:
                return full
    return clean


def vote(readings: Sequence[Reading]) -> Reading:
    """The molecule most readings agree on (stereo counts), in its surest reading; of equally
    frequent ones, the one with the surest reading. Unreadable readings do not vote."""
    groups: Dict[str, list] = {}
    for n, reading in enumerate(readings):
        molecule = _same(reading.text)
        if molecule:
            groups.setdefault(molecule, []).append((reading.mean_logp, -n, reading))
    if not groups:
        return readings[0]
    best = max(groups.values(), key=lambda g: (len(g), max(x[0] for x in g), max(x[1] for x in g)))
    return max(best, key=lambda x: (x[0], x[1]))[2]


# --- the pictures and the order of reading ----------------------------------------------------------

class _Pictures:
    """The pictures of one image by name, each made when it is first asked for. "clean trim" is
    "trim" without the captions, and so on."""

    def __init__(self, image, trimmed: np.ndarray):
        self._image = image
        self._made = {"trim": trimmed}
        self._grey = prep.load_grey(image)
        self._clean = without_captions(self._grey)

    @property
    def has_caption(self) -> bool:
        return self._clean is not None

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._made:
            clean = name.startswith("clean ")
            kind = name.split()[-1]
            if kind == "v2":
                image = Image.fromarray(self._clean) if clean else self._image
                self._made[name] = prep.dec_image(image)
            else:
                margin = SMALLER if kind == "smaller" else prep.MARGIN
                self._made[name] = prep.fit(self._clean if clean else self._grey, margin)
        return self._made[name]


def look(read: Callable[[np.ndarray], Reading], image, trimmed: np.ndarray, first: Reading):
    """(reading, picture): the reading that is kept and the picture it was read from.

    read: picture (uint8) -> Reading. trimmed: prep.trim_image(image); first: its reading.
    Anything that fails on the way keeps `first`."""
    try:
        return _look(read, image, trimmed, first)
    except Exception:
        log.debug("the second look failed; the first reading is kept", exc_info=True)
        return first, trimmed


def _look(read, image, trimmed, first):
    pictures = _Pictures(image, trimmed)
    readings = {"trim": first}

    def reading(name: str) -> Reading:
        if name not in readings:
            readings[name] = read(pictures[name])
        return readings[name]

    def view(name: str) -> Reading:
        if pictures.has_caption:
            return pick_caption(reading(name), reading("clean " + name))
        return reading(name)

    kept = view("trim")
    if kept.least_sure < SURE or not _same(kept.text):
        kept = vote([kept, view("v2"), view("smaller")])
    if needs_second_pass(kept.text) and choose(kept.text, view("v2").text) == "dec":
        kept = view("v2")
    name = next(n for n, r in readings.items() if r is kept)
    return kept, pictures[name]
