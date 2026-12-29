"""Make the fixed image set of the parity harness (run once; the images are committed).

The parity harness (parity.py) checks that a code change gives the same predictions
as decimer 2.8.1. It needs a fixed set of input images. This script draws them with
RDKit and makes variants (transparency, JPEG, grayscale, small, large, dark border,
rotation) of the repository images. It is not needed to run the harness.

Usage:
    python tests/parity/make_parity_images.py
"""
import shutil
from pathlib import Path

from PIL import Image
from PIL import ImageOps
from rdkit import Chem
from rdkit.Chem import Draw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "images"

# Molecules drawn with RDKit. The long peptide gives a SMILES of more than 302
# tokens, which decimer 2.8.1 cannot fully predict (GitHub issue #127).
MOLECULES = {
    "rdkit_aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "rdkit_stereo_trans_dimethylpiperazine": (
        "COc1nc2c(C(=O)Nc3cc4cn(C)nc4cc3OC)ccc(N3C[C@H](C)N[C@@H](C)C3)c2s1"
    ),
    "rdkit_macrocycle_peptide": (
        "O=C1NCCC(=O)N2CCC[C@H]2C(=O)N2C[C@H](F)C[C@H]2C(=O)NCC(=O)N2CCC[C@H]2"
        "C(=O)N2C[C@H](O)C[C@@H]12"
    ),
    "rdkit_charged_salt": "C[N+](C)(C)CCOC(=O)C.[Cl-]",
    "rdkit_steroid": "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
    "rdkit_long_peptide": "N" + "CC(=O)NC(C)C(=O)NC(CO)C(=O)N" * 12 + "CC(=O)O",
}


def draw(smiles, path, size, transparent=False):
    mol = Chem.MolFromSmiles(smiles)
    drawer = Draw.MolDraw2DCairo(size, size)
    if transparent:
        drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    path.write_bytes(drawer.GetDrawingText())


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    for name, smiles in MOLECULES.items():
        size = 1500 if name == "rdkit_long_peptide" else 600
        draw(smiles, OUT / f"{name}.png", size)
    draw(MOLECULES["rdkit_aspirin"], OUT / "rdkit_aspirin_transparent.png", 600, True)

    sources = {
        "caffeine": REPO / "tests" / "caffeine.png",
        "bench0": REPO / "Benchmark" / "test_images" / "DECIMER_test_0.png",
        "bench1": REPO / "Benchmark" / "test_images" / "DECIMER_test_1.png",
        "issue": REPO / "Benchmark" / "test_images" / "github_issue_test.png",
    }
    for name, path in sources.items():
        shutil.copy(path, OUT / f"{name}.png")

    caffeine = Image.open(sources["caffeine"]).convert("RGB")
    caffeine.save(OUT / "caffeine_q90.jpg", quality=90)
    caffeine.convert("L").save(OUT / "caffeine_gray.png")
    caffeine.resize((150, 150 * caffeine.height // caffeine.width)).save(
        OUT / "caffeine_small.png"
    )
    caffeine.resize((2000, 2000 * caffeine.height // caffeine.width)).save(
        OUT / "caffeine_large.png"
    )
    caffeine.rotate(90, expand=True, fillcolor="white").save(
        OUT / "caffeine_rot90.png"
    )
    # GitHub issue #133: a dark border on the right and the bottom changed the result.
    bordered = ImageOps.expand(caffeine, border=(0, 0, 12, 12), fill=(32, 32, 32))
    bordered.save(OUT / "caffeine_dark_border.png")
    ImageOps.expand(caffeine, border=200, fill="white").save(
        OUT / "caffeine_wide_margin.png"
    )

    for path in sorted(OUT.iterdir()):
        print(path.name)


if __name__ == "__main__":
    main()
