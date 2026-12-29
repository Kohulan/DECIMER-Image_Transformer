"""The parity harness compare(): bit-for-bit by default, tolerance mode on request."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "parity", Path(__file__).parent / "parity" / "parity.py"
)
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


def case(value, sha="a", smiles="C"):
    return {"x.png": {"preprocess_sha256": sha, "printed_smiles": smiles,
                      "printed_confidence": [["C", float(value).hex()]]}}


def test_bit_for_bit_by_default():
    assert parity.compare(case(0.5), case(0.5)) == []
    assert len(parity.compare(case(0.5), case(0.50001))) == 1


def test_tolerance_mode_allows_small_confidence_changes_only():
    assert parity.compare(case(0.5), case(0.50001), tolerance=1e-4) == []
    assert len(parity.compare(case(0.5), case(0.51), tolerance=1e-4)) == 1
    # SMILES must still match exactly; a preprocess hash change is only a warning
    assert len(parity.compare(case(0.5), case(0.5, smiles="CC"), tolerance=1e-4)) == 1
    assert parity.compare(case(0.5), case(0.5, sha="b"), tolerance=1e-4) == []


def test_intended_change_is_tolerance_aware():
    name, key = "rdkit_long_peptide.png", "hand_drawn_confidence"
    expected = [["C", (0.5).hex()], ["C", (0.25).hex()]]
    near = [["C", (0.5000001).hex()], ["C", (0.25).hex()], ["C", (0.1).hex()]]
    golden = {name: {key: expected}}
    results = {name: {key: near}}
    assert len(parity.compare(golden, results)) == 1  # bit-for-bit: prefix differs
    assert parity.compare(golden, results, tolerance=1e-4) == []
