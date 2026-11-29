"""Acceptance 21-22: the pricing example, with no pricing code in any check module."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from mc_standard import CheckFailure, RunPlan, check_results
from mc_standard.examples import black_scholes as bs
from mc_standard.tests.helpers import luck_fields

WORKERS = max(1, (os.cpu_count() or 2) - 1)
PACKAGE = Path(__file__).resolve().parents[1]


def test_closed_form_value():
    assert bs.closed_form() == pytest.approx(7.1156, abs=1e-3)


def test_price_interval_contains_closed_form(tmp_path):
    outcome = bs.price(master_seed=20261109, workers=WORKERS, out_dir=tmp_path)
    estimate = outcome["estimate"]
    assert estimate.confidence == 0.99
    assert estimate.lower <= outcome["truth"] <= estimate.upper
    assert estimate.se <= 0.06
    assert check_results(outcome["path"]).passed
    body = outcome["report"]
    assert body["check_name"] == "Tool check"
    assert body["generator_card"]["measure"] == "risk_neutral"


@pytest.mark.parametrize("confidence", [0.95, 0.99])
def test_interval_coverage_over_repeated_runs_passes_gate(confidence):
    result = bs.coverage_gate(master_seed=20261109, workers=WORKERS, runs=1900, confidence=confidence)
    assert result.outcome == "pass", result
    assert result.full_precision


def test_generator_is_refused_where_it_would_be_misuse():
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**luck_fields(generator_card=bs.CARD))
    assert caught.value.rule_id == "O10"


def test_no_check_module_has_pricing_specific_code():
    pattern = re.compile(r"black|scholes|strike|payoff|maturity|\bcall\s+value\b", re.I)
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE).parts
        if {"tests", "examples", "audit", "__pycache__"} & set(parts):
            continue
        assert not pattern.search(path.read_text(encoding="utf-8")), path.name


def test_example_imports_only_existing_checks():
    text = (PACKAGE / "examples" / "black_scholes.py").read_text(encoding="utf-8")
    relative = set(re.findall(r"from \.\.(\w+) import", text))
    assert relative <= {"errors", "gate", "generator_card", "plan", "results", "rng"}
