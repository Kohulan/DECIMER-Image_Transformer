# Copied unchanged (except the import lines) from DECIMER_V3/decimer3_jax/postfix_rules.py on 2026-12-09.
"""Decode-time post-fix rules on prediction text (fair dev/test protocol, 2026-11-23). Pure functions, no model.

expand_abbrev(text)  rule P2. A label atom ``*<r>L</r>`` whose label L is a known abbreviation or a condensed formula
    (OMe, CO2CH3, t-BuO, EtO2C, PMBN, NHBoc, CH2CH3, SO2, ...) is written out as atoms. L is read with a small
    grammar: tokens (CHAIN units with a left and a right bond, TERMINAL groups with one bond, "(group)k" substituents,
    "Me2"-style multiplied groups, CnH2n+1 / CnH2n), read left to right (attachment atom first, "CO2Me") or right to
    left (attachment atom last, "MeO2C"). Hydrogen counts are fixed by the label text, so the label atom's bonds must
    fill the expansion's open valence exactly (CH2 on a one-bond label, CO on a one-bond label, Me on a two-bond label
    are all rejected). Every reading that parses must give the same structure, else the label is left alone.
    Two-bond labels: one attachment atom (CO, SO2, CF2, NBoc, PMBN) or a SYMMETRIC chain (CH2CH2); asymmetric
    bridges (CO2, CONH) are left alone because the drawing direction is unknown. Labels that are a bare element symbol,
    or contain any token outside the grammar (R, R1, X, Y, Z, Ar, A, Q, M, ...), are never touched. Records with a
    CX field ``|...|`` are left alone (added atoms would shift the atom indices in Sg fields). Each expansion is written
    in place (attachment atom at the label position, the rest as branches, new ring-closure numbers unused in the
    record) and kept only if the whole record parses and equals the expansion built independently on the RDKit graph.

neutralise_lone_n(text)  rule P1n. In a record whose net formal charge is negative, N anions ``[N-]``/``[NH-]``/
    ``[n-]`` that are not a known anion are given back their hydrogen (``N`` / ``[nH]``). Kept as anions (exceptions):
    N- bonded to a positively charged atom (azide, diazo, ylide), N- between two sulfonyl groups (sulfonimide,
    triflimide), N- in a five-membered ring with four N (tetrazolide), N- between two nitrile carbons (dicyanamide),
    N- bonded to a metal or metalloid. If any such stand-alone anion (sulfonimide, tetrazolide, dicyanamide) is in the
    record, nothing is changed. If there are more candidate N anions than missing positive charge, nothing is changed.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Optional, Tuple

from rdkit import Chem, RDLogger

from DECIMER.v3.record import RecordError, _ATOM_RE, to_cxsmiles

RDLogger.DisableLog("rdApp.*")

# ------------------------------------------------------------------------------------------------ dictionary
# Provenance: G = general chemistry knowledge (standard abbreviations), A = also a key of decimer3_data.uspto_all.ABBR
# (same expansion, checked by tests), D = added after reading DEV-half errors only (dev_trim).
# CHAIN units: name -> (definition SMILES written left->right, text right->left, directions, provenance).
# The definition gets [*:1] (left bond) prepended and [*:2] (right bond) appended; bracket atoms fix the H count.
# directions: "fr" = may be read in both directions, "r" = only in a right-to-left label (e.g. OC in HOOC).
CHAIN = {
    "CH2": ("[CH2]", "[CH2]", "fr", "G"),
    "CH": ("[CH]", "[CH]", "fr", "G"),
    "C": ("[C]", "[C]", "fr", "G"),
    "NH": ("[NH]", "[NH]", "fr", "G"),
    "HN": ("[NH]", "[NH]", "fr", "G"),
    "N": ("[N]", "[N]", "fr", "G"),
    "O": ("[O]", "[O]", "fr", "G"),
    "S": ("[S]", "[S]", "fr", "G"),
    "Si": ("[Si]", "[Si]", "fr", "G"),
    "P": ("[P]", "[P]", "fr", "G"),
    "Sn": ("[Sn]", "[Sn]", "fr", "G"),
    "CO": ("C(=O)", "C(=O)", "fr", "G"),
    "C(O)": ("C(=O)", "C(=O)", "fr", "G"),
    "C(=O)": ("C(=O)", "C(=O)", "fr", "G"),
    "OC": ("C(=O)", "C(=O)", "r", "G"),          # HOOC, H2NOC, MeOC
    "CO2": ("C(=O)O", "OC(=O)", "fr", "G"),
    "COO": ("C(=O)O", "OC(=O)", "fr", "G"),
    "O2C": ("OC(=O)", "C(=O)O", "fr", "G"),
    "OOC": ("OC(=O)", "C(=O)O", "fr", "G"),
    "SO2": ("S(=O)(=O)", "S(=O)(=O)", "fr", "G"),
    "O2S": ("S(=O)(=O)", "S(=O)(=O)", "fr", "G"),
    "SO": ("S(=O)", "S(=O)", "fr", "G"),
    "SO3": ("S(=O)(=O)O", "OS(=O)(=O)", "fr", "G"),   # SO3Na, SO3K
    "O3S": ("OS(=O)(=O)", "S(=O)(=O)O", "fr", "G"),
    "CF2": ("C(F)(F)", "C(F)(F)", "fr", "G"),
}
_PH = "C1=CC=CC=C1"
# TERMINAL groups: name -> (SMILES with the attachment atom first, directions, provenance). "f" = only as the last
# token of a left->right label (CN, NO2), "r" = only as the first token of a right->left label (NC, O2N), "fr" = both.
TERMINAL = {
    "CH3": ("C", "fr", "A"), "H3C": ("C", "fr", "A"), "Me": ("C", "fr", "A"),
    "Et": ("CC", "fr", "A"), "H5C2": ("CC", "fr", "A"), "Pr": ("CCC", "fr", "A"), "nPr": ("CCC", "fr", "A"), "n-Pr": ("CCC", "fr", "A"),
    "iPr": ("C(C)C", "fr", "A"), "i-Pr": ("C(C)C", "fr", "A"),
    "Bu": ("CCCC", "fr", "A"), "nBu": ("CCCC", "fr", "A"), "n-Bu": ("CCCC", "fr", "A"),
    "iBu": ("CC(C)C", "fr", "A"), "i-Bu": ("CC(C)C", "fr", "A"), "sBu": ("C(C)CC", "fr", "A"),
    "s-Bu": ("C(C)CC", "fr", "G"), "sec-Bu": ("C(C)CC", "fr", "G"),
    "tBu": ("C(C)(C)C", "fr", "A"), "t-Bu": ("C(C)(C)C", "fr", "A"), "But": ("C(C)(C)C", "fr", "A"),
    "tert-Bu": ("C(C)(C)C", "fr", "G"),
    "Ph": (_PH, "fr", "A"), "C6H5": (_PH, "fr", "G"), "H5C6": (_PH, "fr", "G"),
    "Bn": ("CC1=CC=CC=C1", "fr", "A"), "Bz": ("C(=O)C1=CC=CC=C1", "fr", "A"),
    "Ac": ("C(C)=O", "fr", "A"),
    "Boc": ("C(=O)OC(C)(C)C", "fr", "A"), "BOC": ("C(=O)OC(C)(C)C", "fr", "D"), "t-Boc": ("C(=O)OC(C)(C)C", "fr", "G"),
    "t-BOC": ("C(=O)OC(C)(C)C", "fr", "D"), "tBoc": ("C(=O)OC(C)(C)C", "fr", "G"),
    "Cbz": ("C(=O)OCC1=CC=CC=C1", "fr", "A"), "CBZ": ("C(=O)OCC1=CC=CC=C1", "fr", "G"),
    "Fmoc": ("C(=O)OCC1C2=CC=CC=C2C3=CC=CC=C13", "fr", "A"),
    "Alloc": ("C(=O)OCC=C", "fr", "G"), "Troc": ("C(=O)OCC(Cl)(Cl)Cl", "fr", "G"),
    "Piv": ("C(=O)C(C)(C)C", "fr", "G"),
    "Ts": ("S(=O)(=O)C1=CC=C(C)C=C1", "fr", "A"), "Tos": ("S(=O)(=O)C1=CC=C(C)C=C1", "fr", "A"),
    "Ms": ("S(=O)(=O)C", "fr", "A"), "Tf": ("S(=O)(=O)C(F)(F)F", "fr", "A"),
    "TMS": ("[Si](C)(C)C", "fr", "A"), "TES": ("[Si](CC)(CC)CC", "fr", "G"),
    "TBS": ("[Si](C)(C)C(C)(C)C", "fr", "A"), "TBDMS": ("[Si](C)(C)C(C)(C)C", "fr", "A"),
    "TIPS": ("[Si](C(C)C)(C(C)C)C(C)C", "fr", "G"),
    "TBDPS": ("[Si](C1=CC=CC=C1)(C1=CC=CC=C1)C(C)(C)C", "fr", "G"),
    "PMB": ("CC1=CC=C(OC)C=C1", "fr", "G"), "MPM": ("CC1=CC=C(OC)C=C1", "fr", "G"),
    "Trt": ("C(C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "fr", "G"),
    "MOM": ("COC", "fr", "G"), "MEM": ("COCCOC", "fr", "G"), "SEM": ("COCC[Si](C)(C)C", "fr", "G"),
    "THP": ("C1CCCCO1", "fr", "G"),   # "All" (allyl) left out: only seen in the full-set lists of checks1.txt
    "Cy": ("C1CCCCC1", "fr", "A"), "c-Hex": ("C1CCCCC1", "fr", "A"),
    "CF3": ("C(F)(F)F", "fr", "A"), "F3C": ("C(F)(F)F", "fr", "A"),
    "C2F5": ("C(F)(F)C(F)(F)F", "fr", "D"), "F5C2": ("C(F)(F)C(F)(F)F", "fr", "G"),
    "CCl3": ("C(Cl)(Cl)Cl", "fr", "A"), "Cl3C": ("C(Cl)(Cl)Cl", "fr", "G"), "CHF2": ("C(F)F", "fr", "A"),
    "CN": ("C#N", "f", "A"), "NC": ("C#N", "r", "A"),
    "NCO": ("N=C=O", "f", "G"),
    "NO2": ("[N+](=O)[O-]", "f", "A"), "O2N": ("[N+](=O)[O-]", "r", "A"), "NO": ("N=O", "f", "A"),
    "N3": ("N=[N+]=[N-]", "fr", "G"),
    "OH": ("O", "fr", "A"), "HO": ("O", "fr", "A"), "SH": ("S", "fr", "A"), "HS": ("S", "fr", "A"),
    "NH2": ("N", "fr", "A"), "H2N": ("N", "fr", "A"),
    "CHO": ("C=O", "f", "A"), "OHC": ("C=O", "r", "A"),
    "CO2H": ("C(=O)O", "f", "A"), "HO2C": ("C(=O)O", "r", "A"),
    "SO3H": ("S(=O)(=O)O", "f", "A"), "HO3S": ("S(=O)(=O)O", "r", "G"),
    "F": ("F", "fr", "G"), "Cl": ("Cl", "fr", "G"), "Br": ("Br", "fr", "G"), "I": ("I", "fr", "G"),
    "Na": ("[Na]", "fr", "D"), "K": ("[K]", "fr", "D"), "Li": ("[Li]", "fr", "G"),   # dev refs: O[Na], O[K]
}
_ALKYL = re.compile(r"C(\d{1,2})H(\d{1,2})")      # CnH2n+1 (n-alkyl, terminal) or CnH2n (chain), 2 <= n <= 20
_BARE = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Sn", "Se", "Na", "K", "Li", "H"}
_MAXLEN = 40
# Never expanded although the grammar reads them: the same text is drawn for two different groups.
AMBIGUOUS = {"NCS", "SCN", "OCN", "CNO", "ONC", "Z"}   # (iso)thiocyanate, (iso)cyanate, fulminate; Z = Cbz or R
_LABEL = re.compile(r"\*<r>([^<]*)</r>")
_PARAMS = Chem.SmilesParserParams()
_PARAMS.removeHs = False
_RING_AFTER = re.compile(r"(?:[-=#$:/\\]?(?:%\d\d|\d))*")


class _Tok:
    """kind: 'chain' (defn, text_rl), 'term' (smiles), 'sub' (list of k identical terminal-closed fragments)."""
    __slots__ = ("kind", "defn", "text_rl", "dirs", "k", "inner")

    def __init__(self, kind, defn="", text_rl="", dirs="fr", k=1, inner=None):
        self.kind, self.defn, self.text_rl, self.dirs, self.k, self.inner = kind, defn, text_rl, dirs, k, inner


def _segment(s: str) -> List[List[_Tok]]:
    """All tokenisations of s (backtracking)."""
    @lru_cache(maxsize=None)
    def go(i):
        if i == len(s):
            return [[]]
        outs = []
        for nxt, tok in _tokens_at(s, i):
            for rest in go(nxt):
                outs.append([tok] + rest)
                if len(outs) > 64:
                    return outs
        return outs
    return go(0)


def _mult(s, j):
    m = re.match(r"[2-9]", s[j:])
    return (int(m.group(0)), j + 1) if m else (1, j)


def _tokens_at(s, i):
    out = []
    m = _ALKYL.match(s, i)
    if m:
        n, h = int(m.group(1)), int(m.group(2))
        if 2 <= n <= 20 and h == 2 * n + 1:
            out.append((m.end(), _Tok("term", "C" * n)))
        elif 2 <= n <= 20 and h == 2 * n:
            out.append((m.end(), _Tok("chain", "C" * n, "C" * n)))
    if s[i] == "(":
        depth, j = 0, i
        while j < len(s):
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        if j < len(s) and s[i:j + 1] not in CHAIN:
            inner = s[i + 1:j]
            k, nxt = _mult(s, j + 1)
            segs = [t for t in _segment(inner) if t]
            if len(segs) == 1 and len(segs[0]) == 1 and segs[0][0].kind == "chain":
                out.append((nxt, _Tok("chain", segs[0][0].defn * k, segs[0][0].text_rl * k)))  # (CH2)3
            elif segs:
                out.append((nxt, _Tok("sub", k=k, inner=inner)))
    for name, (defn, rl, dirs, _) in CHAIN.items():
        if s.startswith(name, i):
            out.append((i + len(name), _Tok("chain", defn, rl, dirs)))
    for name, (smi, dirs, _) in TERMINAL.items():
        if s.startswith(name, i):
            j = i + len(name)
            k, nxt = _mult(s, j)
            if k > 1:
                out.append((nxt, _Tok("sub", k=k, inner=name)))
            out.append((j, _Tok("term", smi, dirs=dirs)))
    return out


_ORG = {"[CH2]": "C", "[CH]": "C", "[C]": "C", "[NH]": "N", "[N]": "N", "[O]": "O", "[S]": "S", "[P]": "P"}


@lru_cache(maxsize=4096)
def _fragment(label: str, forward_only: bool = False):
    """label -> tuple of distinct readings (marked SMILES, closed). marked: fragment SMILES with fixed-H bracket atoms,
    [*:1] on the attachment atom and [*:2] after the last main-chain atom when the chain is open (not closed by a
    terminal group). A reading is not yet checked for valence; that is done in the record."""
    readings = {}
    for toks in _segment(label):
        for fwd in ((True,) if forward_only else (True, False)):
            r = _assemble(toks if fwd else toks[::-1], fwd)
            if r is not None:
                key = _key(r[0])
                if key is not None:
                    readings.setdefault(key, r)
    return tuple(readings.values())


def _key(marked: str) -> Optional[str]:
    m = Chem.MolFromSmiles(marked, sanitize=False)
    return Chem.MolToSmiles(m) if m is not None else None


def _assemble(toks: List[_Tok], fwd: bool):
    """Tokens in reading order (attachment side first) -> (marked SMILES, closed) or None.
    Chain units are joined in a main chain, substituent groups are branches on the current atom."""
    if not toks or toks[0].kind == "sub":
        return None
    smi, closed = "", False
    for i, t in enumerate(toks):
        if closed:
            return None
        if t.kind == "chain":
            if fwd and t.dirs == "r":
                return None
            if t.dirs == "r" and len(toks) == 1:
                return None
            smi += t.defn if fwd else t.text_rl
        elif t.kind == "term":
            if (fwd and "f" not in t.dirs) or (not fwd and "r" not in t.dirs):
                return None
            smi += _renum_local(t.defn, i)
            closed = True
        else:   # k copies of a substituent group on the current atom
            if i == 0:
                return None
            sub = [x for x in _fragment(t.inner, forward_only=True) if x[1] and _valid_group(x[0])]
            if len(sub) != 1:
                return None
            body = sub[0][0].replace("[*:1]", "", 1)
            for j in range(t.k):
                smi += "(" + _renum_local(body, 10 * i + j) + ")"
    return "[*:1]" + smi + ("" if closed else "[*:2]"), closed


def _valid_group(marked: str) -> bool:
    """A closed substituent group ([*:1] only) that is a complete group: sanitises, no radicals."""
    f = _fixed_h_frag(marked)
    if f is None:
        return False
    frag, head, _ = f
    rw = Chem.RWMol(frag)
    rw.AddBond(head, rw.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return False
    return not any(a.GetNumRadicalElectrons() for a in m.GetAtoms())


def _renum_local(smi: str, salt: int) -> str:
    """Give the ring-closure digits of a group SMILES distinct %nn numbers (salted) so groups never share rings."""
    out, i = [], 0
    while i < len(smi):
        c = smi[i]
        if c == "[":
            j = smi.index("]", i)
            out.append(smi[i:j + 1])
            i = j + 1
        elif c == "%":
            out.append(f"%{(int(smi[i + 1:i + 3]) + 3 * salt) % 40 + 50}")
            i += 3
        elif c.isdigit():
            out.append(f"%{(int(c) + 3 * salt) % 40 + 50}")
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _fixed_h_frag(marked: str):
    """Fragment mol with every heavy atom's H count fixed (as implied with the marks counted as bonds);
    returns (mol without marks, head index, tail index or None)."""
    m = Chem.MolFromSmiles(marked, sanitize=False)   # the open-chain mark may sit on a saturated atom
    if m is None:
        return None
    m.UpdatePropertyCache(strict=False)
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0:
            a.SetNumExplicitHs(a.GetTotalNumHs())
            a.SetNoImplicit(True)
    for a in m.GetAtoms():         # no O-F, N-Cl ... (FO is a misread, not hypofluorite)
        if a.GetSymbol() in ("F", "Cl", "Br", "I") and any(x.GetSymbol() in ("N", "O") for x in a.GetNeighbors()):
            return None
    head = tail = None
    rw = Chem.RWMol(m)
    dummies = []
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            nb = a.GetNeighbors()[0].GetIdx()
            if a.GetAtomMapNum() == 1:
                head = nb
            elif a.GetAtomMapNum() == 2:
                tail = nb
            dummies.append(a.GetIdx())
    for d in sorted(dummies, reverse=True):
        rw.RemoveAtom(d)
        head = head - 1 if head is not None and head > d else head
        tail = tail - 1 if tail is not None and tail > d else tail
    return rw.GetMol(), head, tail


def _symmetric(marked: str) -> bool:
    m = Chem.MolFromSmiles(marked.replace("[*:1]", "[*]").replace("[*:2]", "[*]"))
    if m is None:
        return False
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    d = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    return len(d) == 2 and ranks[d[0]] == ranks[d[1]]


# ------------------------------------------------------------------------------------------------ text helpers
def _body(text: str) -> Optional[Tuple[str, str]]:
    if not text.startswith("<cxsmi>") or "</cxsmi>" not in text:
        return None
    k = text.index("</cxsmi>")
    return text[len("<cxsmi>"):k], text[k:]


def _mol(text: str):
    try:
        cx, _ = to_cxsmiles(text)
    except RecordError:
        return None
    try:
        return Chem.MolFromSmiles(cx, _PARAMS)    # keep [H] atoms so atom indices follow the text
    except Exception:
        return None


def _atom_index(body: str, pos: int) -> int:
    """Index of the atom whose token starts at body[pos] (labels are not atoms)."""
    pre = re.sub(r"<r>[^<]*</r>", "", body[:pos])
    return len(_ATOM_RE.findall(pre))


def _split_atom(txt: str) -> Tuple[str, str, str]:
    """'C(=O)OC' -> ('C', ring digits right after the atom, the rest as raw text '(=O)OC')."""
    m = re.match(r"\[[^\]]+\]|Br|Cl|[BCNOSPFI]", txt)
    i = m.end()
    rings = re.match(r"(?:[-=#$:/\\]?(?:%\d\d|\d))*", txt[i:]).group(0)
    return m.group(0), rings, txt[i + len(rings):]


def _as_branches(rest: str) -> str:
    """'(=O)OC' -> '(=O)(OC)': leading branches kept, the remaining main chain becomes one more branch."""
    i, out = 0, []
    while i < len(rest) and rest[i] == "(":
        depth, j = 0, i
        while True:
            depth += {"(": 1, ")": -1}.get(rest[j], 0)
            if depth == 0:
                break
            j += 1
        out.append(rest[i:j + 1])
        i = j + 1
    if i < len(rest):
        out.append(f"({rest[i:]})")
    return "".join(out)


def _free_ring_numbers(body: str, txt: str) -> str:
    """Map the %nn ring numbers of an inserted fragment to numbers not used in the record."""
    used = set(re.findall(r"%(\d\d)", body)) | set(re.findall(r"(?<![\[\d%])(\d)", re.sub(r"\[[^\]]*\]|<r>[^<]*</r>", "", body)))
    mapping, free = {}, [f"{n:02d}" for n in range(90, 100)] + [f"{n:02d}" for n in range(10, 90)]
    free = [f for f in free if f not in used]

    def sub(mm):
        k = mm.group(1)
        if k not in mapping:
            mapping[k] = free.pop(0)
        return "%" + mapping[k]
    return re.sub(r"%(\d\d)", sub, txt)


def _expected(m, idx: int, frag, head: int, tail: Optional[int], chain: bool):
    """Expansion on the RDKit graph: label atom idx of m replaced by frag (independent of the text edit)."""
    nbrs = [(b.GetOtherAtomIdx(idx), b.GetBondType()) for b in m.GetAtomWithIdx(idx).GetBonds()]
    rw = Chem.RWMol(Chem.CombineMols(m, frag))
    off = m.GetNumAtoms()
    for j, (n, bt) in enumerate(nbrs):
        target = (tail if (chain and j == 1) else head) + off
        rw.AddBond(n, target, bt)
    rw.RemoveAtom(idx)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    lo = off - 1          # fragment atoms shifted by one after removing idx (< off)
    if any(out.GetAtomWithIdx(i).GetNumRadicalElectrons() for i in range(lo, lo + frag.GetNumAtoms())):
        return None
    return out


def _canon_ns(m) -> Optional[str]:
    from DECIMER.v3.hybrid import _clean
    c = _clean(m)
    if c is None:
        return None
    c = Chem.Mol(c)
    Chem.RemoveStereochemistry(c)
    return Chem.MolToSmiles(c)


def _text_for(body: str, bstart: int, bend: int, txt: str, chain: bool) -> Optional[str]:
    after = body[bend:]
    rings = _RING_AFTER.match(after).group(0)
    after = after[len(rings):]
    txt = _free_ring_numbers(body, txt.replace("[*:1]", "").replace("[*:2]", ""))
    prev = bstart > 0 and body[bstart - 1] != "."
    a, r0, rest = _split_atom(txt)
    if chain:                      # prev neighbour -> head (first atom), next connection -> tail (last main-chain atom)
        if prev:
            if rings and not re.search(r"[A-Za-z\]]$", txt):
                return None
            new = txt + rings
        else:                      # first atom of a component: ring closure -> head, next atom -> tail
            if not rings:
                return None
            new = a + r0 + rings + rest
    else:
        new = a + r0 + rings + _as_branches(rest)
    return body[:bstart] + new + after


def _expand_one(text: str, start: int, end: int, label: str) -> Optional[str]:
    body, tail_txt = _body(text)
    m = _mol(text)
    if m is None:
        return None
    bstart, bend = start - len("<cxsmi>"), end - len("<cxsmi>")
    idx = _atom_index(body, bstart)
    if idx >= m.GetNumAtoms():
        return None
    atom = m.GetAtomWithIdx(idx)
    d = atom.GetDegree()
    if atom.GetAtomicNum() != 0 or d not in (1, 2):
        return None
    valid = {}                     # canonical expansion -> (marked, chain)
    for marked, closed in _fragment(label):
        f = _fixed_h_frag(marked)
        if f is None:
            continue
        frag, head, tail = f
        chain = d == 2 and tail is not None and tail != head
        exp = _expected(m, idx, frag, head, tail, chain)
        if exp is None:
            continue
        if chain and not _symmetric(marked):
            return None            # a valid asymmetric bridge reading: drawing direction unknown, leave the label
        key = _canon_ns(exp)
        if key is not None:
            valid.setdefault(key, (marked, chain))
    if len(valid) != 1:
        return None
    key, (marked, chain) = next(iter(valid.items()))
    org = marked
    for k, v in _ORG.items():
        org = org.replace(k, v)
    for txt in (org, marked):      # plain organic-subset atoms first, fixed-H brackets if the H count differs
        new_body = _text_for(body, bstart, bend, txt, chain)
        if new_body is None:
            continue
        cand = "<cxsmi>" + new_body + tail_txt
        cm = _mol(cand)
        if cm is not None and _canon_ns(cm) == key:
            return cand
    return None


def expand_abbrev(text: str) -> str:
    """Rule P2 (see module doc). Returns text unchanged when nothing applies."""
    parts = _body(text)
    if parts is None or "<r>" not in parts[0] or "|" in parts[0] or _mol(text) is None:
        return text
    pos = len("<cxsmi>")
    while True:
        body_end = text.index("</cxsmi>")
        mm = _LABEL.search(text, pos, body_end)
        if mm is None:
            return text
        lab = mm.group(1)
        pos = mm.end()
        if not lab or lab in _BARE or lab in AMBIGUOUS or len(lab) > _MAXLEN:
            continue
        cand = _expand_one(text, mm.start(), mm.end(), lab)
        if cand is not None:
            pos = mm.start()
            text = cand


# ------------------------------------------------------------------------------------------------ P1n
_METAL_FREE = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}   # H B C N O F Si P S Cl Se Br I (non-metals)
_N_TOKENS = {"[N-]": "N", "[NH-]": "N", "[n-]": "[nH]"}


def _sulfonyl(a) -> bool:
    return a.GetSymbol() == "S" and sum(1 for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
                                        and b.GetOtherAtom(a).GetSymbol() == "O") >= 2


def _standalone_anion(a, m) -> bool:
    nb = list(a.GetNeighbors())
    if sum(_sulfonyl(x) for x in nb) >= 2:                                   # sulfonimide / triflimide
        return True
    if sum(1 for x in nb if x.GetSymbol() == "C" and any(b.GetBondType() == Chem.BondType.TRIPLE and
           b.GetOtherAtom(x).GetSymbol() == "N" for b in x.GetBonds())) >= 2:  # dicyanamide
        return True
    ri = m.GetRingInfo()
    for ring in ri.AtomRings():                                              # tetrazolide
        if a.GetIdx() in ring and len(ring) == 5 and sum(m.GetAtomWithIdx(i).GetSymbol() == "N" for i in ring) >= 4:
            return True
    return False


def neutralise_lone_n(text: str) -> str:
    """Rule P1n (see module doc). Returns text unchanged when nothing applies."""
    parts = _body(text)
    if parts is None or "-]" not in parts[0]:
        return text
    m = _mol(text)
    if m is None:
        return text
    net = sum(a.GetFormalCharge() for a in m.GetAtoms())
    if net >= 0:
        return text
    cands = []
    for a in m.GetAtoms():
        if a.GetSymbol() != "N" or a.GetFormalCharge() != -1:
            continue
        nb = list(a.GetNeighbors())
        if any(x.GetFormalCharge() > 0 for x in nb):
            continue                                                        # azide, diazo, ylide
        if any(x.GetAtomicNum() not in _METAL_FREE and x.GetAtomicNum() != 0 for x in nb):
            continue                                                        # bonded to a metal
        if _standalone_anion(a, m):
            return text
        cands.append(a.GetIdx())
    if not cands or len(cands) > -net:
        return text
    body, tail_txt = parts
    # atom tokens in order (labels skipped) -> positions
    spans, k, pos = [], 0, 0
    for piece in re.split(r"(<r>[^<]*</r>)", body.split("|", 1)[0]):
        if not piece.startswith("<r>"):
            for t in _ATOM_RE.finditer(piece):
                spans.append((pos + t.start(), pos + t.end(), t.group(0)))
        pos += len(piece)
    if len(spans) != m.GetNumAtoms():
        return text
    new = body
    for i in sorted(cands, reverse=True):
        s, e, tok = spans[i]
        if tok not in _N_TOKENS:
            return text
        new = new[:s] + _N_TOKENS[tok] + new[e:]
    cand = "<cxsmi>" + new + tail_txt
    cm = _mol(cand)
    if cm is None:
        return text
    for i in cands:   # same atom order: each neutralised N has charge 0 and one more H
        a0, a1 = m.GetAtomWithIdx(i), cm.GetAtomWithIdx(i)
        if a1.GetSymbol() != "N" or a1.GetFormalCharge() != 0 or a1.GetTotalNumHs() != a0.GetTotalNumHs() + 1:
            return text
    return cand
