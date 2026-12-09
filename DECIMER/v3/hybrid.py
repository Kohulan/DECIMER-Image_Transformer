"""Hybrid preprocessing rule C of DECIMER 3, and the RDKit helpers it needs.

Copied unchanged on 2026-12-09 from DECIMER_V3: _clean, pred_mol and _canon from
decimer3_jax/score_benchmark.py; _no_ez and n_marked_ez from decimer3_jax/count_ez_omit.py;
_unmarked_ez_capable, needs_second_pass and choose from decimer3_jax/hybrid_prep.py.

Rule C: read the image with the trim preprocessing. Run the second (DECIMER 2 style,
"dec") pass only if needs_second_pass(trim prediction): it is unreadable, or it has an
acyclic double bond that could carry a cis/trans mark but has none (about 3 % of
images). choose() keeps trim; it takes dec only if both are the same molecule apart from
cis/trans marks and dec marks more acyclic double bonds; an unreadable trim prediction is
replaced by a readable dec one.
"""
from __future__ import annotations

from rdkit import Chem, RDLogger

from DECIMER.v3.record import RecordError, to_cxsmiles

RDLogger.DisableLog("rdApp.*")


def _clean(m):
    if m is None:
        return None
    m = Chem.RWMol(m)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)
            a.SetAtomMapNum(0)
            for p in ("dummyLabel", "molFileAlias", "_MolFileRLabel"):
                if a.HasProp(p):
                    a.ClearProp(p)
    try:
        m = Chem.RemoveHs(m.GetMol(), sanitize=False)
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m


def pred_mol(text: str):
    try:
        cx, _ = to_cxsmiles(text)
    except RecordError:
        return None
    try:
        return _clean(Chem.MolFromSmiles(cx))
    except Exception:
        return None


def _canon(m, stereo: bool) -> str:
    m = Chem.Mol(m)
    if not stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _no_ez(m):
    s = Chem.MolToSmiles(m).replace("/", "").replace("\\", "")
    m2 = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m2) if m2 is not None else s


def n_marked_ez(m) -> int:
    return sum(1 for b in m.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing()
               and b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ,
                                     Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS))


def _unmarked_ez_capable(m) -> int:
    n = 0
    for si in Chem.FindPotentialStereo(Chem.Mol(m)):
        if si.type == Chem.StereoType.Bond_Double and si.specified != Chem.StereoSpecified.Specified:
            if not m.GetBondWithIdx(si.centeredOn).IsInRing():
                n += 1
    return n


def needs_second_pass(trim_text: str) -> bool:
    m = pred_mol(trim_text)
    return m is None or _unmarked_ez_capable(m) > 0


def choose(trim_text: str, dec_text: str | None) -> str:
    """'trim' or 'dec' (rule C)."""
    t = pred_mol(trim_text)
    d = pred_mol(dec_text) if dec_text is not None else None
    if t is None:
        return "dec" if d is not None else "trim"
    if d is not None and _no_ez(d) == _no_ez(t) and n_marked_ez(d) > n_marked_ez(t):
        return "dec"
    return "trim"
