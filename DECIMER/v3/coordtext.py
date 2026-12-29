"""The coordinate block of DECIMER 3: tokens -> 2D atom coordinates. No RDKit.

A record with coordinates reads <cxsmi>SMILES</cxsmi>«TOKENS»<end>. The block has one
entry per atom after atom 0, in the order of the atom tokens of the SMILES body:
- an atom with a tree parent p (the atom written before it, after branches): a turn
  angle relative to the bond into p (absolute if p has no incoming bond): one of 16
  standard angles, or ϙ + 2 value tokens; then, only if the bond is not about one unit
  long, ϛ + 2 value tokens (length x 100);
- the first atom of a fragment (after "."): ‖ + 2 value tokens (absolute angle from the
  previous fragment root) + 3 value tokens (distance x 20).
Coordinates come out in bond-length units (unit = median tree-bond length), atom 0 at
the origin, y axis UP (the CDK coordinates the records were made from; the scorer of
the coordinate study compares them with MOL-file coordinates without any flip).

Ported on 2026-12-20 from DECIMER_V3 (read-only there, not imported at run time):
- parse_tree: decimer3_jax/graph.py parse_graph_tree (unchanged; it also returns the
  bonds) and decimer3_jax/coordtext.py parse_tree;
- decode and the constants: decimer3_jax/coordtext.py (unchanged);
- decode_prefix: new here; decode as far as the block fits (the drop-in app of the
  coordinate study, dropapp/app.py decode_partial).
tests/test_v3_coords.py checks the port against the original on real model outputs.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- decimer3_jax/coordtext.py
ANGLES = [
    ("α", 0.0), ("β", math.pi / 6), ("γ", -math.pi / 6),
    ("δ", math.pi - 5 * math.pi / 7), ("ε", -(math.pi - 5 * math.pi / 7)),
    ("ζ", math.pi / 3), ("η", -math.pi / 3),
    ("θ", math.pi - 3 * math.pi / 5), ("ι", -(math.pi - 3 * math.pi / 5)),
    ("κ", math.pi / 2), ("λ", -math.pi / 2),
    ("μ", 2 * math.pi / 3), ("ν", -2 * math.pi / 3),
    ("ξ", 5 * math.pi / 6), ("ο", -5 * math.pi / 6), ("π", math.pi),
]
VALUES = list("бджзийлцчшщъыьэюяё")          # base-18 digits
OPEN, CLOSE, FRAG, PFX_ANGLE, PFX_SCALE = "«", "»", "‖", "ϙ", "ϛ"
TOKENS = [OPEN, CLOSE, FRAG, PFX_ANGLE, PFX_SCALE] + [c for c, _ in ANGLES] + VALUES

QFACT = 50.0      # angle quantisation: 1/50 rad
DIST_FACT = 20.0  # fragment distance quantisation: 1/20 bond length

_ANGLE = dict(ANGLES)
_BASE = len(VALUES)


def _norm(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


def _dec(chars: Sequence[str]) -> int:
    n = 0
    for c in chars:
        n = n * _BASE + VALUES.index(c)
    return n


def _dq_angle(chars) -> float:
    return (_dec(chars) + 0.5) / QFACT - math.pi


# ---------------------------------------------------------------- decimer3_jax/graph.py
NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC = 0, 1, 2, 3, 4
_BOND_SYMBOL = {"-": SINGLE, "/": SINGLE, "\\": SINGLE, "=": DOUBLE, "#": TRIPLE, "$": TRIPLE, ":": AROMATIC}
_ATOM_RE = re.compile(r"\[[^\]]+\]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\*")
_RING_RE = re.compile(r"[0-9]|%[0-9]{2}")


def _aromatic(tok: str) -> bool:
    if tok.startswith("["):
        m = re.match(r"\[[0-9]*([A-Za-z*])", tok)
        return bool(m) and m.group(1).islower()
    return tok.islower()


def parse_graph_tree(tokens: Sequence[str]):
    """(atom_positions, bonds, parents) of the tokens of a record: atom_positions[i] is
    the index in tokens of atom i; bonds (i, j, bond class) with i < j; parents[i] = the
    atom that atom i is bonded to by the SMILES tree (the atom written before it, after
    branches), -1 for the first atom of each fragment. Ring closures are not tree bonds.
    Only the SMILES body counts (after <cxsmi>, up to the first "|" or </cxsmi>); an
    inline label <r>...</r> is not an atom."""
    positions: List[int] = []
    parents: List[int] = []
    bonds: List[Tuple[int, int, int]] = []
    in_body, in_label = False, False
    prev = -1                     # atom index the next atom bonds to (-1: none)
    stack: List[int] = []
    pending = None                # bond symbol class seen since the last atom
    rings = {}                    # ring label -> (atom index, bond class or None)
    arom: List[bool] = []

    def bond_class(a: int, b: int, sym):
        if sym is not None:
            return sym
        return AROMATIC if arom[a] and arom[b] else SINGLE

    for k, tok in enumerate(tokens):
        if tok == "<cxsmi>":
            in_body = True
            continue
        if not in_body:
            continue
        if tok in ("</cxsmi>", "|", "<end>"):
            break
        if tok == "<r>":
            in_label = True
            continue
        if tok == "</r>":
            in_label = False
            continue
        if in_label:
            continue
        if _ATOM_RE.fullmatch(tok):
            a = len(positions)
            positions.append(k)
            parents.append(prev)
            arom.append(_aromatic(tok))
            if prev >= 0:
                bonds.append((prev, a, bond_class(prev, a, pending)))
            prev, pending = a, None
        elif tok in _BOND_SYMBOL:
            pending = _BOND_SYMBOL[tok]
        elif tok == "(":
            stack.append(prev)
        elif tok == ")":
            prev = stack.pop() if stack else prev
            pending = None
        elif tok == ".":
            prev, pending = -1, None
        elif _RING_RE.fullmatch(tok):
            if tok in rings:
                a, sym0 = rings.pop(tok)
                sym = pending if pending is not None else sym0
                bonds.append((min(a, prev), max(a, prev), bond_class(a, prev, sym)))
            else:
                rings[tok] = (prev, pending)
            pending = None
    return positions, bonds, parents


def parse_tree(tokens: Sequence[str]):
    """(atom_positions, parents): parents[i] = tree parent of atom i (-1 for a fragment root)."""
    positions, _, parents = parse_graph_tree(tokens)
    return positions, parents


# ---------------------------------------------------------------- decoding
def decode(parents: Sequence[int], block: Sequence[str]) -> Optional[np.ndarray]:
    """(n, 2) coordinates in bond-length units (y up), or None if the block does not
    fit the atoms (wrong token, too few or too many entries). Unchanged from
    decimer3_jax/coordtext.py: "valid" in the coordinate study means this is not None."""
    n = len(parents)
    toks = list(block)
    if toks[:1] == [OPEN]:
        toks = toks[1:]
    if toks[-1:] == [CLOSE]:
        toks = toks[:-1]
    xy = np.zeros((n, 2), np.float64)
    inc = {}
    root, k = 0, 0
    try:
        for a in range(1, n):
            p = parents[a]
            if p < 0:
                if toks[k] != FRAG:
                    return None
                if len(toks[k + 1:k + 6]) != 5:
                    return None
                ang, dist = _dq_angle(toks[k + 1:k + 3]), _dec(toks[k + 3:k + 6]) / DIST_FACT
                k += 6
                xy[a] = xy[root] + dist * np.array([math.cos(ang), math.sin(ang)])
                root = a
                continue
            t = toks[k]
            if t in _ANGLE:
                turn, k = _ANGLE[t], k + 1
            elif t == PFX_ANGLE:
                if len(toks[k + 1:k + 3]) != 2:
                    return None
                turn, k = _dq_angle(toks[k + 1:k + 3]), k + 3
            else:
                return None
            cd = _norm(turn + inc[p]) if p in inc else turn
            length = 1.0
            if k < len(toks) and toks[k] == PFX_SCALE:
                if len(toks[k + 1:k + 3]) != 2:
                    return None
                length, k = _dec(toks[k + 1:k + 3]) / 100.0, k + 3
            xy[a] = xy[p] + length * np.array([math.cos(cd), math.sin(cd)])
            inc[a] = cd
    except (IndexError, ValueError):
        return None
    return xy if k == len(toks) else None


def decode_prefix(parents: Sequence[int], block: Sequence[str]) -> Tuple[np.ndarray, int]:
    """decode() as far as the block fits: (xy (n, 2), k), atoms 0..k-1 placed (k = n:
    every atom has an entry; the block may still have tokens left over, which decode()
    rejects). The same arithmetic as decode(), so a block that decode() accepts gives
    the same numbers."""
    n = len(parents)
    toks = list(block)
    if toks[:1] == [OPEN]:
        toks = toks[1:]
    if toks[-1:] == [CLOSE]:
        toks = toks[:-1]
    xy = np.zeros((n, 2), np.float64)
    inc = {}
    root, k = 0, 0
    for a in range(1, n):
        try:
            p = parents[a]
            if p < 0:
                if toks[k] != FRAG or len(toks[k + 1:k + 6]) != 5:
                    return xy, a
                ang, dist = _dq_angle(toks[k + 1:k + 3]), _dec(toks[k + 3:k + 6]) / DIST_FACT
                k += 6
                xy[a] = xy[root] + dist * np.array([math.cos(ang), math.sin(ang)])
                root = a
                continue
            t = toks[k]
            if t in _ANGLE:
                turn, k = _ANGLE[t], k + 1
            elif t == PFX_ANGLE and len(toks[k + 1:k + 3]) == 2:
                turn, k = _dq_angle(toks[k + 1:k + 3]), k + 3
            else:
                return xy, a
            cd = _norm(turn + inc[p]) if p in inc else turn
            length = 1.0
            if k < len(toks) and toks[k] == PFX_SCALE:
                if len(toks[k + 1:k + 3]) != 2:
                    return xy, a
                length, k = _dec(toks[k + 1:k + 3]) / 100.0, k + 3
            xy[a] = xy[p] + length * np.array([math.cos(cd), math.sin(cd)])
            inc[a] = cd
        except (IndexError, ValueError, KeyError):
            return xy, a
    return xy, n
