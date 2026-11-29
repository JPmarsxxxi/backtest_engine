"""Acceptance 4: every keeps/breaks claim on every card has a measure, and each measure holds."""
from __future__ import annotations

import pytest

from mc_generators.claims import CLAIMS
from mc_generators.known_answers.keeps_breaks import MEASURES, measure_claim


def test_every_claim_names_existing_measures():
    missing = [(c.claim_id, m) for c in CLAIMS for m in c.measures if m not in MEASURES]
    assert not missing


def test_no_measure_is_unused():
    used = {m for c in CLAIMS for m in c.measures}
    assert set(MEASURES) - used == set()


@pytest.mark.parametrize("claim", CLAIMS, ids=[c.claim_id for c in CLAIMS])
def test_claim_holds(claim):
    for result in measure_claim(claim, master_seed=20261114, size=40):
        assert result["holds"], result
