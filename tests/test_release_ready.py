"""Checks that must pass before a release. Not run by default: pytest -m release"""
import pytest

import DECIMER.decimer as decimer_module

pytestmark = pytest.mark.release

SPECS = dict(decimer_module.V2_MODEL_SPECS, DECIMER_3=decimer_module.V3_MODEL_SPEC,
             DECIMER_3_NC=decimer_module.V3_NC_MODEL_SPEC,
             DECIMER_3_TORCH=decimer_module.V3_TORCH_MODEL_SPEC,
             DECIMER_3_NC_TORCH=decimer_module.V3_NC_TORCH_MODEL_SPEC)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_model_has_a_published_url_and_checksum(name):
    spec = SPECS[name]
    assert spec.url.startswith("https://"), f"{name}: the zip file is not published yet"
    assert len(spec.sha256) == 64, f"{name}: no SHA-256"
