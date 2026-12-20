"""The result of predict_SMILES(..., coordinates=True)."""
from dataclasses import dataclass
from typing import Optional, Tuple

COORDINATE_SOURCES = ("image", "image + generated", "generated")


@dataclass(frozen=True)
class DecimerResult:
    """A DECIMER 3 prediction with 2D atom coordinates.

    Attributes:
        smiles: the string that predict_SMILES returns without coordinates=True (same
            output and postprocess options), character for character.
        molblock: the molecule as an MDL MOL block (V2000; V3000 if it is too large for
            V2000) with 2D coordinates (bond length about 1.5, y axis up), or None if
            RDKit cannot read the prediction (then atom_sources is empty and
            coordinate_source is None). Atoms are in the order of the atoms in the
            CXSMILES of the prediction; explicit [H] atoms are kept; a labelled R-group
            atom keeps its label as the atom alias.
        coordinate_source: where the coordinates come from: "image" (every atom from
            the coordinate block that the model read from the image), "image +
            generated" (the atoms of the image block that pass the checks, the rest
            placed by RDKit around them), "generated" (all placed by RDKit), or None.
            "image" means that the atoms passed geometry checks (bond lengths, no atoms
            on top of each other), not that every position is verified.
        atom_sources: per atom of the MOL block, "image" or "generated".

    str(result) is result.smiles.
    """

    smiles: str
    molblock: Optional[str]
    coordinate_source: Optional[str]
    atom_sources: Tuple[str, ...]

    def __str__(self) -> str:
        return self.smiles
