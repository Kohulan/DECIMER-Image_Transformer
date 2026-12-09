# Copied unchanged (except the import lines) from DECIMER_V3/decimer3_data/record.py on 2026-12-09.
"""DECIMER-3 training record: target text, tokens and atom coordinates.

The blueprint (section b) asks for one unified record for molecules and
Markush structures, and for coordinates to stay OUT of the target text
(a separate, decoupled coordinate head learns them).

Target text
    <cxsmi>SMILES-with-inline-labels[|other CX fields|]</cxsmi>[<stable>table</stable>]

    * An atom label (R-group, attachment point) follows the atom it labels:
      ``*<r>R1</r>``. Inline labels need no re-indexing when atom order changes.
    * CX fields other than coordinates and atom labels (``m:``, ``Sg:``, ...)
      are kept verbatim between ``|`` characters.
    * ``<stable>`` holds a substituent table as text. Synthetic RanDepict
      images have no table, so it is left out when empty.
    * An ordinary molecule is the case with no labels and no CX fields.

Coordinates
    float32 array (n_atoms, 2), one row per atom in the order the atoms appear
    in the target SMILES. Units are CDK layout units (bond length about 1.5),
    y axis points UP (image y points down). Normalise at training time.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIALS = [PAD, START, END, UNK]  # PAD must stay id 0 (trainers mask on 0)
CXSMI_OPEN, CXSMI_CLOSE = "<cxsmi>", "</cxsmi>"
R_OPEN, R_CLOSE = "<r>", "</r>"
STABLE_OPEN, STABLE_CLOSE = "<stable>", "</stable>"
TAGS = [CXSMI_OPEN, CXSMI_CLOSE, R_OPEN, R_CLOSE, STABLE_OPEN, STABLE_CLOSE]
# Reserved now so organometallic targets need no retokenising later
# (blueprint b: dative bonds and an eta marker).
RESERVED_FUTURE = ["->", "<-", "<eta>"]

_ATOM = r"\[[^\]]+\]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\*"
_ATOM_RE = re.compile(_ATOM)
_TOKEN_RE = re.compile(
    r"</?cxsmi>|</?stable>|</?r>|<eta>|<ns>|<n>|->|<-"   # <n>, <ns>: substituent-table separators (MarkushGrapher)
    r"|(?<=<r>)[^<]+"  # a whole label is one token
    r"|%[0-9]{2}|" + _ATOM + r"|.",
    re.S,
)
_RECORD_RE = re.compile(r"<cxsmi>(.*?)</cxsmi>(?:<stable>(.*)</stable>)?", re.S)


class RecordError(ValueError):
    """A structure that cannot become a training record. ``reason`` is a short
    key for counting skips (for example ``"oov"`` or ``"atom_count"``)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Record:
    text: str
    coords: Optional[np.ndarray]  # (n_atoms, 2) float32, or None


def tokenize(text: str) -> List[str]:
    """Split target text into tokens. Lossless: ``"".join(tokenize(t)) == t``."""
    return _TOKEN_RE.findall(text)


def split_cxsmiles(cx: str) -> Tuple[str, str]:
    """Return (SMILES, CX extension body without the outer bars)."""
    cx = cx.strip()
    if " |" in cx and cx.endswith("|"):
        smi, ext = cx.split(" |", 1)
        return smi, ext[:-1]
    return cx, ""


def _split_ext(ext: str) -> Tuple[Optional[str], Optional[str], str]:
    """Take the atom-label block and the coordinate block out of a CX body.

    Returns (labels_body, coords_body, rest). ``rest`` keeps every other field
    verbatim (``m:``, ``Sg:``, ...). Atom values (``$_AV:...$``) are dropped:
    in RanDepict output they are toolkit leftovers (RDKit writes ``&#42;`` on
    R-group atoms), not chemistry, and they are never drawn.
    """
    labels = coords = None
    rest: List[str] = []
    i = 0
    while i < len(ext):
        ch = ext[i]
        if ch == "$":
            j = ext.index("$", i + 1)
            body = ext[i + 1 : j]
            if not body.startswith("_AV:"):
                labels = body
            i = j + 1
        elif ch == "(":
            j = ext.index(")", i + 1)
            coords = ext[i + 1 : j]
            i = j + 1
        else:
            rest.append(ch)
            i += 1
    rest_s = re.sub(",+", ",", "".join(rest)).strip(",")
    return labels, coords, rest_s


def _parse_coords(body: str) -> np.ndarray:
    """``"x,y,z;x,y,z;..."`` (empty field = 0) -> float32 (n, 2)."""
    points = []
    for entry in body.split(";"):
        parts = entry.split(",")
        x = float(parts[0] or 0)
        y = float(parts[1] or 0) if len(parts) > 1 else 0.0
        points.append((x, y))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def record_from_cxsmiles(cx: str, substituent_table: str = "") -> Record:
    """Build a record from a CDK CXSMILES (labels and coordinates optional)."""
    smi, ext = split_cxsmiles(cx)
    labels_body, coords_body, rest = _split_ext(ext)
    labels = labels_body.split(";") if labels_body else []

    pieces: List[str] = []
    last = 0
    n_atoms = 0
    for i, m in enumerate(_ATOM_RE.finditer(smi)):
        pieces.append(smi[last : m.end()])
        last = m.end()
        n_atoms = i + 1
        label = labels[i] if i < len(labels) else ""
        if label:
            if "<" in label or ">" in label:
                raise RecordError("bad_label", label)
            pieces.append(f"{R_OPEN}{label}{R_CLOSE}")
    pieces.append(smi[last:])
    if len(labels) > n_atoms and any(labels[n_atoms:]):
        raise RecordError("label_count", f"{len(labels)} labels, {n_atoms} atoms")

    coords = None
    if coords_body is not None:
        coords = _parse_coords(coords_body)
        if len(coords) != n_atoms:
            raise RecordError("atom_count", f"{len(coords)} coords, {n_atoms} atoms")

    text = CXSMI_OPEN + "".join(pieces)
    if rest:
        text += f"|{rest}|"
    text += CXSMI_CLOSE
    if substituent_table:
        text += f"{STABLE_OPEN}{substituent_table}{STABLE_CLOSE}"
    return Record(text=text, coords=coords)


def labels_to_brackets(cx: str) -> str:
    """``*C |$R1$|`` -> ``[R1]C``: labelled dummy atoms in bracket form, which
    CDK reads back as labelled pseudo atoms and RanDepict's routing recognises."""
    rec = record_from_cxsmiles(split_cxsmiles(cx)[0] + _labels_only(cx))
    body = rec.text[len(CXSMI_OPEN) : -len(CXSMI_CLOSE)]
    return re.sub(r"\*<r>([^<]+)</r>", r"[\1]", body)


def _labels_only(cx: str) -> str:
    labels, _, _ = _split_ext(split_cxsmiles(cx)[1])
    return f" |${labels}$|" if labels else ""


def to_cxsmiles(text: str) -> Tuple[str, str]:
    """Target text -> (standard CXSMILES without coordinates, substituent table).

    Use this to score predictions with RDKit or CDK. Raises RecordError if the
    text is not a well-formed record.
    """
    m = _RECORD_RE.fullmatch(text)
    if not m:
        raise RecordError("malformed", text[:80])
    body, table = m.group(1), m.group(2) or ""
    ext = ""
    if "|" in body:
        k = body.index("|")
        body, ext = body[:k], body[k + 1 :].rstrip("|")

    labels: Dict[int, str] = {}
    out: List[str] = []
    n_atoms = 0
    for piece in re.split(r"(<r>[^<]*</r>)", body):
        if piece.startswith(R_OPEN):
            if n_atoms == 0:
                raise RecordError("malformed", "label before any atom")
            labels[n_atoms - 1] = piece[len(R_OPEN) : -len(R_CLOSE)]
        else:
            n_atoms += len(_ATOM_RE.findall(piece))
            out.append(piece)

    fields = []
    if labels:
        fields.append("$" + ";".join(labels.get(i, "") for i in range(max(labels) + 1)) + "$")
    if ext:
        fields.append(ext)
    smi = "".join(out)
    return (smi + " |" + ",".join(fields) + "|" if fields else smi), table


class Vocab:
    """Token <-> id map. ``<pad>`` is id 0."""

    def __init__(self, tokens: Sequence[str], meta: Optional[dict] = None):
        ordered = list(SPECIALS) + [t for t in dict.fromkeys(tokens) if t not in SPECIALS]
        self.itos = ordered
        self.stoi = {t: i for i, t in enumerate(ordered)}
        self.meta = dict(meta or {})

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    def encode(self, text: str) -> np.ndarray:
        """Text -> int32 ids with <start>/<end>, NOT padded. Raises on OOV."""
        ids = [self.stoi[START]]
        for tok in tokenize(text):
            idx = self.stoi.get(tok)
            if idx is None:
                raise RecordError("oov", tok)
            ids.append(idx)
        ids.append(self.stoi[END])
        return np.asarray(ids, dtype=np.int32)

    def decode(self, ids: Sequence[int]) -> str:
        """Ids -> text. Stops at <end>; skips <pad>/<start>."""
        out = []
        for i in ids:
            tok = self.itos[int(i)]
            if tok == END:
                break
            if tok in (PAD, START):
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump({"tokens": self.itos, "meta": self.meta}, fh, indent=1)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path) as fh:
            data = json.load(fh)
        vocab = cls(data["tokens"], data.get("meta"))
        if vocab.itos != data["tokens"]:
            raise ValueError(f"{path}: token order is not canonical (specials first)")
        return vocab


def reserved_tokens() -> List[str]:
    """Tokens every vocabulary gets, seen in the data or not."""
    ring = [str(d) for d in range(10)] + [f"%{d}" for d in range(10, 100)]
    bonds = ["-", "=", "#", "$", ":", "/", "\\", ".", "(", ")", "|", "~"]
    return TAGS + RESERVED_FUTURE + ring + bonds
