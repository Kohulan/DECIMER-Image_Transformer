"""2D atom coordinates of a DECIMER 3 prediction: predict_SMILES(..., coordinates=True).

The decode writes a coordinate block after the CXSMILES (model.ForcedBlock). This module
turns that block into the atom coordinates of the final prediction:

1. The block is read with the parser of the coordinate study (coordtext): one entry per
   atom of the text of the decode pass that produced the prediction, in atom order. As
   far as the block fits, atoms are placed (coordtext.decode_prefix).
2. Checks (block units, L = median length of the bonds between placed atoms): an atom
   is kept if the atom it is placed from is kept (its tree parent; for the first atom
   of a fragment, the first atom of the previous fragment), every bond to a kept atom
   is 0.5 L to 2 L long, and no kept atom it is not bonded to is closer than 0.3 L. A
   block that the study's parser rejects (coordtext.decode is None: missing or extra
   entries, so the entries may be out of step with the atoms) keeps only the atoms
   before the first atom that fails.
3. Post-processing (rule P2, the m7 rules) rewrites the text after the decode. Atoms are
   carried to the final text by matching the atom tokens of the two texts (labels
   included, difflib) and then checked on the RDKit graphs: same element, same bonds to
   the other matched atoms. Atoms that post-processing added or changed get no image
   coordinates. (Hybrid rule C picks one of two decode passes; the block is that of the
   chosen pass.)
4. The molecule is built from the final CXSMILES (RDKit, explicit [H] atoms kept, atoms
   in text order) and scaled so that the median bond between image atoms is 1.5 (the
   RDKit bond length). All atoms from the image: "image". At least 3: the others are
   placed by RDKit (Compute2DCoords with the image atoms fixed): "image + generated".
   Fewer than 3: all placed by RDKit: "generated". If RDKit puts a generated atom on top
   of another atom (closer than 0.3 bond lengths) or a bond of a generated atom crosses
   another bond, the image atoms involved and the rest of their ring systems are left to
   RDKit as well and the layout is redone (at most 3 times; then, if it is still not
   clean and RDKit's own layout of the molecule is, that one is used; chosen on the dev
   rows of the coordinate study, not on the test images). If
   the MOL block of an image layout does not read back as the same molecule (for example
   a cis/trans double bond drawn the other way round), the generated layout is used.
   The generated layout is RDKit's default one (Compute2DCoords). If that one puts atoms
   on top of each other or bonds across each other, CoordGen's layout is used when it has
   fewer such atoms (DECIMER.ai#24: crowded biaryls such as 2,2',6,6'-tetraphenylbiphenyl).
"""
from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from DECIMER.result import DecimerResult
from DECIMER.v3 import coordtext as ct
from DECIMER.v3.record import RecordError, to_cxsmiles, tokenize

BOND_MIN, BOND_MAX = 0.5, 2.0  # a bond to a kept atom: BOND_MIN L .. BOND_MAX L long
CLASH = 0.3                    # two atoms that are not bonded: at least CLASH L apart
MIN_IMAGE_ATOMS = 3            # fewer image atoms: generate all
RDKIT_BOND = 1.5               # the bond length of RDKit depictions
_MOVED = 1e-3                  # a fixed atom that RDKit moved further than this is "generated"
_RETRIES = 3                   # layouts redone after generated atoms landed on other atoms
_BRACKET = re.compile(r"\[\d*([A-Z][a-z]?|[a-z][a-z]?|\*)")


def _rdkit():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def record_mol(text: str):
    """RDKit molecule of a record text with the atoms in text order ([H] atoms kept),
    or None if the text is not a record or RDKit cannot read it."""
    Chem = _rdkit()
    try:
        cx, _ = to_cxsmiles(text)
    except RecordError:
        return None
    params = Chem.SmilesParserParams()
    params.removeHs = False
    try:
        return Chem.MolFromSmiles(cx, params)
    except Exception:
        return None


def _token_element(tok: str) -> int:
    """Atomic number of an atom token (as tok_elem in the study's scorer; * is 0)."""
    from rdkit import Chem
    if tok.startswith("["):
        m = _BRACKET.match(tok)
        sym = m.group(1) if m else "?"
    else:
        sym = tok
    if sym == "*":
        return 0
    return Chem.GetPeriodicTable().GetAtomicNumber(sym[0].upper() + sym[1:])


def _atoms_match(mol, toks: Sequence[str], positions: Sequence[int]) -> bool:
    if mol is None or mol.GetNumAtoms() != len(positions):
        return False
    try:
        return all(mol.GetAtomWithIdx(i).GetAtomicNum() == _token_element(toks[p])
                   for i, p in enumerate(positions))
    except Exception:
        return False


def check_atoms(xy: np.ndarray, k: int, bonds, parents: Sequence[int], valid: bool) -> List[bool]:
    """Which of the placed atoms 0..k-1 to keep (module doc, step 2)."""
    n = len(parents)
    kept = [False] * n
    if k == 0:
        return kept
    nb: Dict[int, set] = {}
    for i, j, _ in bonds:
        nb.setdefault(i, set()).add(j)
        nb.setdefault(j, set()).add(i)
    lengths = [float(np.hypot(*(xy[i] - xy[j]))) for i, j, _ in bonds if i < k and j < k]
    unit = float(np.median(lengths)) if lengths else 1.0
    if unit < 1e-6:
        return kept
    root = 0
    for m in range(k):
        p = parents[m]
        if m == 0:
            ok = True
        elif p >= 0:
            ok = kept[p]
        else:
            ok = kept[root]
            root = m
        if ok:
            near = nb.get(m, set())
            for j in range(m):
                if not kept[j]:
                    continue
                d = float(np.hypot(*(xy[m] - xy[j])))
                if j in near:
                    if not BOND_MIN * unit <= d <= BOND_MAX * unit:
                        ok = False
                        break
                elif d < CLASH * unit:
                    ok = False
                    break
        if not ok and not valid:
            break  # entries may be out of step from here on
        kept[m] = ok
    return kept


def image_atoms(text: str, block: str, mol=None):
    """Image coordinates of the atoms of a record text: (xy (n, 2) in block units,
    kept flags, valid), or None if there is no block or the block's atoms do not match
    the molecule. valid: the study's parser accepts the block (coordtext.decode)."""
    if not block:
        return None
    toks = tokenize(text)
    positions, bonds, parents = ct.parse_graph_tree(toks)
    if not parents:
        return None
    if mol is not None and not _atoms_match(mol, toks, positions):
        return None
    xy, k = ct.decode_prefix(parents, list(block))
    valid = k == len(parents) and ct.decode(parents, list(block)) is not None
    return xy, check_atoms(xy, k, bonds, parents, valid), valid


def _atom_keys(text: str) -> List[str]:
    """One string per atom of a record text: the atom token and its inline label."""
    toks = tokenize(text)
    positions, _, _ = ct.parse_graph_tree(toks)
    keys = []
    for p in positions:
        label = toks[p + 1:p + 4]
        keys.append(toks[p] + ("".join(label) if label[:1] == ["<r>"] else ""))
    return keys


def atom_map(text_a: str, mol_a, text_b: str, mol_b) -> Dict[int, int]:
    """Atom index in text_a -> atom index in text_b for the atoms that post-processing
    left alone (module doc, step 3)."""
    if text_a == text_b:
        return {i: i for i in range(mol_a.GetNumAtoms())}
    ka, kb = _atom_keys(text_a), _atom_keys(text_b)
    if len(ka) != mol_a.GetNumAtoms() or len(kb) != mol_b.GetNumAtoms():
        return {}
    mp = {}
    for blk in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_matching_blocks():
        for t in range(blk.size):
            mp[blk.a + t] = blk.b + t
    mp = {a: b for a, b in mp.items()
          if mol_a.GetAtomWithIdx(a).GetAtomicNum() == mol_b.GetAtomWithIdx(b).GetAtomicNum()}
    changed = True
    while changed:
        changed = False
        inv = {b: a for a, b in mp.items()}
        for a, b in list(mp.items()):
            na = {mp[n.GetIdx()] for n in mol_a.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() in mp}
            nb = {n.GetIdx() for n in mol_b.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() in inv}
            if na != nb:
                del mp[a]
                changed = True
                break
    return mp


def _set_labels(mol) -> None:
    """Keep R-group labels in the MOL block (atom alias): the CXSMILES labels are read
    into "atomLabel", which the MOL writer leaves out."""
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.HasProp("atomLabel") and not atom.HasProp("molFileAlias"):
            atom.SetProp("molFileAlias", atom.GetProp("atomLabel"))


def _molblock(mol) -> str:
    Chem = _rdkit()
    try:
        return Chem.MolToMolBlock(mol)
    except Exception:
        return Chem.MolToMolBlock(mol, kekulize=False)


def _same_molecule(mol, molblock: str) -> bool:
    """The MOL block reads back as the molecule (stereo included)."""
    Chem = _rdkit()
    try:
        back = Chem.MolFromMolBlock(molblock, removeHs=False)
        return back is not None and Chem.MolToSmiles(back) == Chem.MolToSmiles(mol)
    except Exception:
        return False


def _generated(mol) -> Tuple[str, str, Tuple[str, ...]]:
    """All atoms laid out by RDKit (module doc, step 4). When RDKit's default layout puts
    atoms on top of each other or bonds across each other (_clashes), CoordGen's layout is
    used instead if it has fewer such atoms and reads back as the same molecule."""
    from rdkit.Chem import rdDepictor
    mol.RemoveAllConformers()
    rdDepictor.Compute2DCoords(mol)
    n = mol.GetNumAtoms()
    block = _molblock(mol)
    clash = _clashes(mol, mol.GetConformer().GetPositions()[:, :2], set(range(n)))
    if clash:
        other = _coordgen(mol)
        if other is not None:
            pos = other.GetConformer().GetPositions()[:, :2]
            other_block = _molblock(other)
            if len(_clashes(other, pos, set(range(n)))) < len(clash) and _same_molecule(mol, other_block):
                mol.RemoveAllConformers()
                mol.AddConformer(other.GetConformer(), assignId=True)
                block = other_block
    return block, "generated", ("generated",) * n


def _coordgen(mol):
    """A copy of mol laid out by CoordGen and scaled to the RDKit bond length, or None."""
    from rdkit import Chem
    copy = Chem.Mol(mol)
    copy.RemoveAllConformers()
    try:
        from rdkit.Chem import rdCoordGen  # not in every RDKit build
        rdCoordGen.AddCoords(copy)
    except Exception:
        return None
    if copy.GetNumConformers() == 0:
        return None
    conf = copy.GetConformer()
    pos = conf.GetPositions()
    lengths = [float(np.hypot(*(pos[b.GetBeginAtomIdx()][:2] - pos[b.GetEndAtomIdx()][:2])))
               for b in copy.GetBonds()]
    unit = float(np.median(lengths)) if lengths else 0.0
    if unit > 1e-6:
        for i, (x, y, _) in enumerate(pos):
            conf.SetAtomPosition(i, (x * RDKIT_BOND / unit, y * RDKIT_BOND / unit, 0.0))
    return copy


def _ring_systems(mol) -> List[set]:
    """The atoms of each ring system (rings that share atoms merged)."""
    systems: List[set] = []
    for ring in mol.GetRingInfo().AtomRings():
        ring = set(ring)
        for other in [s for s in systems if s & ring]:
            systems.remove(other)
            ring |= other
        systems.append(ring)
    return systems


def _crosses(p1, p2, p3, p4) -> bool:
    """The segments p1-p2 and p3-p4 cross (proper intersection)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    eps = 1e-9
    return (orient(p1, p2, p3) * orient(p1, p2, p4) < -eps
            and orient(p3, p4, p1) * orient(p3, p4, p2) < -eps)


def _clashes(mol, pos: np.ndarray, generated: set) -> set:
    """Atoms of the pairs closer than CLASH x the median bond length, and of the pairs of
    crossing bonds, in which at least one atom is generated."""
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    lengths = [float(np.hypot(*(pos[i] - pos[j]))) for i, j in bonds]
    if not lengths or not generated:
        return set()
    limit = CLASH * float(np.median(lengths))
    out = set()
    for i in generated:
        d = np.hypot(*(pos - pos[i]).T)
        d[i] = np.inf
        for j in np.flatnonzero(d < limit):
            out |= {i, int(j)}
    for k, (a, b) in enumerate(bonds):
        for u, v in bonds[k + 1:]:
            atoms = {a, b, u, v}
            if len(atoms) == 4 and atoms & generated and _crosses(pos[a], pos[b], pos[u], pos[v]):
                out |= atoms
    return out


def layout(mol, image: Dict[int, Tuple[float, float]]) -> Tuple[str, str, Tuple[str, ...]]:
    """(MOL block, coordinate_source, atom_sources) for an RDKit molecule and the image
    coordinates (block units) of some of its atoms (module doc, step 4)."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Geometry import Point2D

    n = mol.GetNumAtoms()
    if len(image) < MIN_IMAGE_ATOMS:
        return _generated(mol)
    lengths = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in image and j in image:
            lengths.append(float(np.hypot(image[i][0] - image[j][0], image[i][1] - image[j][1])))
    unit = float(np.median(lengths)) if lengths else 1.0
    scale = RDKIT_BOND / unit if unit > 1e-6 else RDKIT_BOND
    pts = {i: (scale * x, scale * y) for i, (x, y) in image.items()}
    mol.RemoveAllConformers()
    if len(pts) == n:
        conf = Chem.Conformer(n)
        conf.Set3D(False)
        for i, (x, y) in pts.items():
            conf.SetAtomPosition(i, (x, y, 0.0))
        mol.AddConformer(conf, assignId=True)
        source = "image"
        sources = ["image"] * n
    else:
        systems = _ring_systems(mol)
        for attempt in range(_RETRIES + 1):
            if len(pts) < MIN_IMAGE_ATOMS:
                return _generated(mol)
            mol.RemoveAllConformers()
            rdDepictor.Compute2DCoords(mol, coordMap={i: Point2D(x, y) for i, (x, y) in pts.items()},
                                       canonOrient=False)
            pos = mol.GetConformer().GetPositions()[:, :2]
            sources = ["generated"] * n
            for i, (x, y) in pts.items():
                if abs(pos[i][0] - x) <= _MOVED and abs(pos[i][1] - y) <= _MOVED:
                    sources[i] = "image"
            clash = _clashes(mol, pos, {i for i in range(n) if sources[i] == "generated"})
            if not clash:
                break
            if attempt == _RETRIES:
                # still not clean: the RDKit layout of the whole molecule, if that one is
                gen = _generated(Chem.Mol(mol))
                back = Chem.MolFromMolBlock(gen[0], removeHs=False)
                if back is not None and not _clashes(back, back.GetConformer().GetPositions()[:, :2], set(range(n))):
                    return gen
                break
            # a generated atom landed on another atom, or a bond to a generated atom crosses
            # another bond: the image atoms there (and the rest of their ring systems) are
            # laid out by RDKit too, and the layout is redone
            drop = {a for a in clash if a in pts}
            for ring in systems:
                if ring & drop:
                    drop |= ring
            pts = {i: p for i, p in pts.items() if i not in drop}
        kept = sources.count("image")
        if kept < MIN_IMAGE_ATOMS:
            return _generated(mol)
        source = "image" if kept == n else "image + generated"
    block = _molblock(mol)
    if not _same_molecule(mol, block):
        gen = _generated(Chem.Mol(mol))
        if _same_molecule(mol, gen[0]):
            return gen
    return block, source, tuple(sources)


def build_result(smiles: str, text: str, block: str, final_text: str) -> DecimerResult:
    """The DecimerResult of a prediction. smiles: the output string of the prediction;
    text and block: the record text and the coordinate block of the decode pass that
    produced it; final_text: the record text after post-processing."""
    mol = record_mol(final_text)
    if mol is None:
        return DecimerResult(smiles=smiles, molblock=None, coordinate_source=None, atom_sources=())
    _set_labels(mol)
    try:
        image: Dict[int, Tuple[float, float]] = {}
        used = mol if text == final_text else record_mol(text)
        found = image_atoms(text, block, used) if used is not None else None
        if found is not None:
            xy, kept, _ = found
            mp = atom_map(text, used, final_text, mol)
            for a, keep in enumerate(kept):
                if keep and a in mp:
                    image[mp[a]] = (float(xy[a][0]), float(xy[a][1]))
        molblock, source, sources = layout(_copy(mol), image)
    except Exception:  # an RDKit failure in the image layout: lay out the molecule as RDKit does
        try:
            molblock, source, sources = _generated(_copy(mol))
        except Exception:
            return DecimerResult(smiles=smiles, molblock=None, coordinate_source=None, atom_sources=())
    return DecimerResult(smiles=smiles, molblock=molblock, coordinate_source=source,
                         atom_sources=sources)


def _copy(mol):
    return _rdkit().Mol(mol)
