"""Checks that must pass before a release. Not run by default: pytest -m release"""
import pytest

import DECIMER.decimer as decimer_module

pytestmark = pytest.mark.release


@pytest.mark.parametrize("name", sorted(decimer_module.V2_MODEL_SPECS))
def test_every_model_has_a_published_url_and_checksum(name):
    spec = decimer_module.V2_MODEL_SPECS[name]
    assert spec.url.startswith("https://"), f"{name}: the zip file is not published yet"
    assert len(spec.sha256) == 64, f"{name}: no SHA-256"
