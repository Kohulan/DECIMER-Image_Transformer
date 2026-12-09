# Copied unchanged (except the import lines) from DECIMER_V3/decimer3_jax/postfix_m7.py on 2026-12-09.
"""Decode-time post-fix rules for model 7 (OPEN 90 M) predictions. Fair dev/test protocol, 2026-11-30.

Pure functions on prediction text (``<cxsmi>...</cxsmi>`` records), no model. Designed on the dev half (dev_trim) of
OPEN 90 M (m7_open90_rv3@575000, hybrid C + P2) only; see analysis/m7_postfix/FREEZE_RECORD.txt.

Background (analysis/fable_m7why/REPORT.md): model 7 OPEN reads the abbreviation "Ph" as the element Pb (sometimes
Pt) and "Ts" as Ta, and writes NH / OH / CH groups drawn without the H as charged or radical atoms ([N-], [N], [O],
[O-], [CH2]). Each rule below undoes one of these readings, under restrictions that keep real anions and radicals.

Rules (apply_rules runs them in ORDER):
  R1a element_abbrev(text, "Pb")  1-connected [Pb] -> phenyl.
  R1b element_abbrev(text, "Pt")  1-connected [Pt] -> phenyl.
  R1c element_abbrev(text, "Ta")  1-connected [Ta] -> tosyl (S(=O)(=O)-C6H4-CH3, para).
      Only an exact ``[El]`` token (neutral, no H) with one single bond to C, N, O, P or S; never in a ring bond, never
      in a record with a CX field ``|...|`` (inserted atoms would shift its atom indices).
  R2  neutralise_n_anion  N anion ([N-], [NH-], [n-]) -> N with one more H. Kept: N- bonded to a positive atom
      (azide, diazo, ylide) or to a metal; records holding a stand-alone N anion (N- between two S that carry two O
      each = sulfonimide, also when written S(O)(O); N- between two nitrile carbons = dicyanamide; N- in a 5-ring with
      >= 3 N = triazolide / tetrazolide) are left whole. Only when the record's net charge is negative and there are
      no more candidate N anions than missing positive charge (salts with a drawn counter-cation and zwitterions stay).
  R3  fill_n_radical      neutral N radical ([N], [NH]) -> N with its radical electrons as H. Not when bonded to O
      (nitroxide family), to a positive atom or to a metal.
  R4a fill_o_radical      neutral O radical ([O]) with one bond -> OH. Not when bonded to N (nitroxide, e.g. TEMPO),
      to a positive atom or to a metal.
  R4b neutralise_alkoxide [O-] with one bond to a non-aromatic, all-single-bond carbon that carries >= 1 H (primary
      or secondary alkoxide) -> OH. Kept: carboxylate, enolate, phenolate, sulfonate, phosphate, N-oxide, nitro,
      tertiary alkoxide, metal or positive neighbour. Only when the net charge is negative and there are no more
      candidates than missing positive charge.
  R5  fill_c_radical      neutral C radical with only single bonds, not aromatic, not a chiral token -> C with its
      radical electrons as H. Unsaturated C radicals are kept (seen as real radicals in hand-drawn refs on dev).
  Every radical / anion rule needs at least one bond on the atom (lone [O], [N], [C] fragments are kept).

Each rewrite is done in place on the text (atom order, labels ``*<r>..</r>``, CX fields and the substituent table
kept) and kept only if the new record parses and equals the same change made independently on the RDKit graph of
the old record (canonical SMILES with stereo). On any failure or exception the original text is returned.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

from DECIMER.v3.record import _ATOM_RE
from DECIMER.v3.postfix_rules import _METAL_FREE, _body, _mol

RDLogger.DisableLog("rdApp.*")

ORDER = ["R1a", "R1b", "R1c", "R2", "R3", "R4a", "R4b", "R5"]
_ELEM_RULE = {"R1a": "Pb", "R1b": "Pt", "R1c": "Ta"}

# group text, attachment atom first (used when the neighbour comes before the element token) and attachment atom
# last (neighbour after the token, i.e. the token starts a fragment); {r} = a ring number free in the record.
# The SMILES gives the group for the independent graph check (atom 0 = attachment atom).
_GROUPS = {
    "ph": ("C{r}=CC=CC=C{r}", "C{r}=CC=CC=C{r}", "c1ccccc1"),
    "ts": ("S(=O)(=O)C{r}=CC=C(C)C=C{r}", "CC{r}=CC=C(C=C{r})S(=O)(=O)", "S(=O)(=O)c1ccc(C)cc1"),
}
_ELEM_GROUP = {"Pb": "ph", "Pt": "ph", "Ta": "ts"}
_ABBR_NEIGHBOURS = {6, 7, 8, 15, 16}                       # C N O P S
_RING_BOND_AFTER = re.compile(r"[-=#$:/\\]?(?:%\d\d|\d)")
_BRACKET = re.compile(r"\[(\d*)([A-Z][a-z]?|[a-z][a-z]?)(H\d*)?([+-]\d*|[+-]{2,})?(:\d+)?\]")   # no '@' tokens


# ------------------------------------------------------------------------------------------------ helpers
def _parse(text: str):
    """(body, tail, mol, spans) or None. spans[i] = (start, end, token) of atom i in body (labels skipped, CX part
    excluded); mol keeps explicit [H] atoms so its atom order follows the text."""
    parts = _body(text)
    if parts is None:
        return None
    m = _mol(text)
    if m is None:
        return None
    body, tail = parts
    spans, pos = [], 0
    for piece in re.split(r"(<r>[^<]*</r>)", body.split("|", 1)[0]):
        if not piece.startswith("<r>"):
            for t in _ATOM_RE.finditer(piece):
                spans.append((pos + t.start(), pos + t.end(), t.group(0)))
        pos += len(piece)
    if len(spans) != m.GetNumAtoms():
        return None
    return body, tail, m, spans


def _key(m) -> Optional[str]:
    try:
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def _net(m) -> int:
    return sum(a.GetFormalCharge() for a in m.GetAtoms())


def _plain(a) -> bool:
    """At least one bond, no positively charged neighbour, no metal neighbour."""
    nb = list(a.GetNeighbors())
    if not nb:
        return False
    if any(x.GetFormalCharge() > 0 for x in nb):
        return False
    return all(x.GetAtomicNum() in _METAL_FREE or x.GetAtomicNum() == 0 for x in nb)


def _all_single(a) -> bool:
    return all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds())


def _sulfonyl_like(a) -> bool:
    """S carrying two or more O (S(=O)(=O) or the S(O)(O) writing)."""
    return a.GetSymbol() == "S" and sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "O") >= 2


def _standalone_n_anion(a, m) -> bool:
    """N anions that are real stand-alone anions: sulfonimide, dicyanamide, triazolide / tetrazolide."""
    nb = list(a.GetNeighbors())
    if sum(_sulfonyl_like(x) for x in nb) >= 2:
        return True
    if sum(1 for x in nb if x.GetSymbol() == "C" and any(b.GetBondType() == Chem.BondType.TRIPLE and
           b.GetOtherAtom(x).GetSymbol() == "N" for b in x.GetBonds())) >= 2:
        return True
    for ring in m.GetRingInfo().AtomRings():
        if a.GetIdx() in ring and len(ring) == 5 and sum(m.GetAtomWithIdx(i).GetSymbol() == "N" for i in ring) >= 3:
            return True
    return False


# ------------------------------------------------------------------------------------------------ H / charge edits
def _edit_h(text: str, pick: Callable) -> str:
    """Give atoms picked by pick(mol) -> [(idx, n_h_added)] charge 0, no radical and n more H (text + graph check)."""
    p = _parse(text)
    if p is None:
        return text
    body, tail, m, spans = p
    cands = pick(m)
    if not cands:
        return text
    new = body
    for idx, add in sorted(cands, reverse=True):
        s, e, tok = spans[idx]
        mm = _BRACKET.fullmatch(tok)
        if mm is None or add < 1:
            return text
        iso, el, h, _q, amap = mm.groups()
        h0 = 0 if not h else (1 if h == "H" else int(h[1:]))
        a = m.GetAtomWithIdx(idx)
        if h0 != a.GetTotalNumHs() or el.capitalize() != a.GetSymbol():
            return text
        hs = h0 + add
        new = new[:s] + f"[{iso}{el}{'H' if hs == 1 else f'H{hs}'}{amap or ''}]" + new[e:]
    cand = "<cxsmi>" + new + tail
    cm = _mol(cand)
    if cm is None or cm.GetNumAtoms() != m.GetNumAtoms():
        return text
    exp = Chem.RWMol(m)
    for idx, add in cands:
        a = exp.GetAtomWithIdx(idx)
        hs = a.GetTotalNumHs() + add
        a.SetFormalCharge(0)
        a.SetNumRadicalElectrons(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(hs)
    exp = exp.GetMol()
    try:
        Chem.SanitizeMol(exp)
    except Exception:
        return text
    changed = dict(cands)
    for a0, a1 in zip(m.GetAtoms(), cm.GetAtoms()):
        i = a0.GetIdx()
        if a1.GetSymbol() != a0.GetSymbol():
            return text
        if i in changed:
            if a1.GetFormalCharge() != 0 or a1.GetNumRadicalElectrons() != 0 or \
                    a1.GetTotalNumHs() != a0.GetTotalNumHs() + changed[i]:
                return text
        elif (a1.GetFormalCharge(), a1.GetNumRadicalElectrons(), a1.GetTotalNumHs()) != \
                (a0.GetFormalCharge(), a0.GetNumRadicalElectrons(), a0.GetTotalNumHs()):
            return text
    k1, k2 = _key(cm), _key(exp)
    if k1 is None or k1 != k2:
        return text
    return cand


def _safe(fn: Callable[[str], str], text: str) -> str:
    try:
        out = fn(text)
        return out if isinstance(out, str) else text
    except Exception:
        return text


def _pick_n_anion(m) -> List[Tuple[int, int]]:
    cands = []
    for a in m.GetAtoms():
        if a.GetSymbol() != "N" or a.GetFormalCharge() != -1 or a.GetNumRadicalElectrons():
            continue
        if _standalone_n_anion(a, m):
            return []
        if _plain(a):
            cands.append((a.GetIdx(), 1))
    if not cands or len(cands) > -_net(m):
        return []
    return cands


def _pick_n_radical(m) -> List[Tuple[int, int]]:
    return [(a.GetIdx(), a.GetNumRadicalElectrons()) for a in m.GetAtoms()
            if a.GetSymbol() == "N" and a.GetFormalCharge() == 0 and a.GetNumRadicalElectrons() > 0 and _plain(a)
            and not any(x.GetSymbol() == "O" for x in a.GetNeighbors())]


def _pick_o_radical(m) -> List[Tuple[int, int]]:
    return [(a.GetIdx(), a.GetNumRadicalElectrons()) for a in m.GetAtoms()
            if a.GetSymbol() == "O" and a.GetFormalCharge() == 0 and a.GetNumRadicalElectrons() > 0
            and a.GetDegree() == 1 and _plain(a) and a.GetNeighbors()[0].GetSymbol() != "N"]


def _pick_alkoxide(m) -> List[Tuple[int, int]]:
    cands = []
    for a in m.GetAtoms():
        if a.GetSymbol() != "O" or a.GetFormalCharge() != -1 or a.GetNumRadicalElectrons() or a.GetDegree() != 1:
            continue
        if not _plain(a):
            continue
        x = a.GetNeighbors()[0]
        if x.GetSymbol() == "C" and not x.GetIsAromatic() and _all_single(x) and x.GetTotalNumHs() >= 1:
            cands.append((a.GetIdx(), 1))
    if not cands or len(cands) > -_net(m):
        return []
    return cands


def _pick_c_radical(m) -> List[Tuple[int, int]]:
    return [(a.GetIdx(), a.GetNumRadicalElectrons()) for a in m.GetAtoms()
            if a.GetSymbol() == "C" and a.GetFormalCharge() == 0 and a.GetNumRadicalElectrons() > 0
            and not a.GetIsAromatic() and _all_single(a) and _plain(a)]


# ------------------------------------------------------------------------------------------------ public rules
def neutralise_n_anion(text: str) -> str:
    """Rule R2 (see module doc). Returns text unchanged when nothing applies."""
    if "-]" not in text:
        return text
    return _safe(lambda t: _edit_h(t, _pick_n_anion), text)


def fill_n_radical(text: str) -> str:
    """Rule R3 (see module doc)."""
    if "[N" not in text and "[n" not in text:
        return text
    return _safe(lambda t: _edit_h(t, _pick_n_radical), text)


def fill_o_radical(text: str) -> str:
    """Rule R4a (see module doc)."""
    if "[O" not in text and "[o" not in text:
        return text
    return _safe(lambda t: _edit_h(t, _pick_o_radical), text)


def neutralise_alkoxide(text: str) -> str:
    """Rule R4b (see module doc)."""
    if "[O-]" not in text:
        return text
    return _safe(lambda t: _edit_h(t, _pick_alkoxide), text)


def fill_c_radical(text: str) -> str:
    """Rule R5 (see module doc)."""
    if "[C" not in text and "[c" not in text:
        return text
    return _safe(lambda t: _edit_h(t, _pick_c_radical), text)


def _free_ring_labels(body: str, n: int) -> Optional[List[str]]:
    smi = re.sub(r"\[[^\]]*\]|<r>[^<]*</r>", "", body.split("|", 1)[0])
    used = set(re.findall(r"%(\d\d)", smi))
    used_1 = set(re.findall(r"(\d)", re.sub(r"%\d\d", "", smi)))
    free = [d for d in "123456789" if d not in used_1] + [f"%{k}" for k in range(10, 100) if f"{k:02d}" not in used]
    return free[:n] if len(free) >= n else None


def _element_abbrev(text: str, el: str) -> str:
    tok = f"[{el}]"
    if tok not in text:
        return text
    p = _parse(text)
    if p is None:
        return text
    body, tail, m, spans = p
    if "|" in body:
        return text
    hits = []
    for a in m.GetAtoms():
        if a.GetSymbol() != el or a.GetDegree() != 1 or a.GetFormalCharge() != 0 or a.GetTotalNumHs() != 0:
            continue
        x = a.GetNeighbors()[0]
        b = m.GetBondBetweenAtoms(a.GetIdx(), x.GetIdx())
        if x.GetAtomicNum() not in _ABBR_NEIGHBOURS or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        s, e, t = spans[a.GetIdx()]
        if t != tok or _RING_BOND_AFTER.match(body, e):
            continue
        hits.append((a.GetIdx(), x.GetIdx() > a.GetIdx()))
    if not hits:
        return text
    labels = _free_ring_labels(body, len(hits))
    if labels is None:
        return text
    fwd, rev, gsmi = _GROUPS[_ELEM_GROUP[el]]
    new = body
    for (idx, nb_after), r in zip(sorted(hits, reverse=True), labels):
        s, e, _ = spans[idx]
        new = new[:s] + (rev if nb_after else fwd).format(r=r) + new[e:]
    cand = "<cxsmi>" + new + tail
    cm = _mol(cand)
    if cm is None:
        return text
    g = Chem.MolFromSmiles(gsmi)
    exp = Chem.RWMol(m)
    for idx, _ in hits:                       # in place: the element atom becomes the attachment atom
        a = exp.GetAtomWithIdx(idx)
        ga = g.GetAtomWithIdx(0)
        a.SetAtomicNum(ga.GetAtomicNum())
        a.SetIsAromatic(ga.GetIsAromatic())
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
        a.SetNumRadicalElectrons(0)
        mp = {0: idx}
        for gx in g.GetAtoms():
            if gx.GetIdx():
                na = Chem.Atom(gx.GetAtomicNum())
                na.SetIsAromatic(gx.GetIsAromatic())
                mp[gx.GetIdx()] = exp.AddAtom(na)
        for gb in g.GetBonds():
            exp.AddBond(mp[gb.GetBeginAtomIdx()], mp[gb.GetEndAtomIdx()], gb.GetBondType())
    exp = exp.GetMol()
    try:
        Chem.SanitizeMol(exp)
    except Exception:
        return text
    k1, k2 = _key(cm), _key(exp)
    if k1 is None or k1 != k2:
        return text
    return cand


def element_abbrev(text: str, el: str) -> str:
    """Rules R1a/R1b/R1c: a 1-connected [el] (Pb, Pt or Ta) read for an abbreviation is written out (see module doc)."""
    if el not in _ELEM_GROUP:
        raise ValueError(el)
    return _safe(lambda t: _element_abbrev(t, el), text)


RULES: Dict[str, Callable[[str], str]] = {
    "R1a": lambda t: element_abbrev(t, "Pb"),
    "R1b": lambda t: element_abbrev(t, "Pt"),
    "R1c": lambda t: element_abbrev(t, "Ta"),
    "R2": neutralise_n_anion,
    "R3": fill_n_radical,
    "R4a": fill_o_radical,
    "R4b": neutralise_alkoxide,
    "R5": fill_c_radical,
}


def apply_rules(text: str, names: Optional[Sequence[str]] = None) -> str:
    """Apply the named rules (default: all, in ORDER) one after the other. Unknown names raise KeyError; a rule that
    fails keeps its input."""
    names = list(ORDER if names is None else names)
    fns = [RULES[n] for n in names]
    for fn in fns:
        text = _safe(fn, text)
    return text
