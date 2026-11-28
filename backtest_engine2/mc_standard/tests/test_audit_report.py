"""AUDIT.md covers every old name (acceptance 23), every caller is mapped (24), no access was denied (28),
and a run where every repetition failed is never shown as a pass (26)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from mc_standard.audit import build_report, connection_scan

PACKAGE = Path(__file__).resolve().parents[1]
ENGINE2 = PACKAGE.parent
REPO = ENGINE2.parent
ROUTINE = REPO.parent / "backtest-routine"
RESULTS = PACKAGE / "audit" / "results"
AUDIT = PACKAGE / "AUDIT.md"


def _public_names() -> list[str]:
    # backtest/simulation was removed 2026-11-21 (SPEC_ENGINE Part D); the audit's read-only copy holds its __all__
    tree = ast.parse((ENGINE2 / "mc_standard" / "audit" / "old_simulation" / "__init__.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return sorted(ast.literal_eval(node.value))
    raise AssertionError("no __all__")


needs_audit = pytest.mark.skipif(not AUDIT.exists(), reason="AUDIT.md not built yet")


@needs_audit
def test_every_public_name_and_module_is_in_the_audit():
    text = AUDIT.read_text(encoding="utf-8")
    missing = [n for n in _public_names() if f"`{n}`" not in text]
    modules = sorted(p.stem for p in (ENGINE2 / "signal_eval" / "simulation").glob("*.py") if p.stem != "__init__")
    missing += [m for m in modules if f"signal_eval.simulation.{m}" not in text]
    assert not missing, missing


@needs_audit
@pytest.mark.skipif(not ROUTINE.exists(), reason="backtest-routine not present")
def test_a_repeat_scan_finds_no_caller_missing_from_the_map():
    rows = json.loads((RESULTS / "connection_callers.json").read_text(encoding="utf-8"))
    outside = {(r["file"], r["line"]) for r in rows if r["kind"] in build_report.INDEX_KINDS}
    again = {(r["file"], r["line"]) for r in connection_scan.scan(REPO, ROUTINE) if r["kind"] in build_report.INDEX_KINDS}
    assert again <= outside, sorted(again - outside)
    text = AUDIT.read_text(encoding="utf-8")
    for r in rows:  # Engine and routine lines in full, with their code.
        if r["kind"] == "engine or routine code":
            assert f"`{r['file']}:{r['line']}`" in text, (r["file"], r["line"])
    index = text.split(build_report.INDEX_HEADING, 1)[1]
    listed: set[tuple[str, int]] = set()
    for line in index.splitlines():
        if line.startswith("- `"):
            file, numbers = line[3:].split("`: ", 1)
            listed |= {(file, int(n)) for n in numbers.split(", ")}
    assert outside <= listed, sorted(outside - listed)[:10]  # Every caller line, not counts or three examples.


@needs_audit
def test_access_log_shows_the_guard_ran_and_denied_nothing():
    log = (RESULTS / "_access_log.txt").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("GUARD") for line in log)
    assert not [line for line in log if line.startswith("DENIED")]


def test_a_run_where_every_repetition_failed_is_inconclusive():
    gate = {"measure": "false_alarm", "events": 0, "n": 1, "outcome": "pass", "rate": 0.0, "lower": 0.0, "upper": 0.995,
            "full_precision": False, "failed_repetitions": 1900, "first_failure": "ValueError: made up"}
    assert build_report.verdict(gate, gate)[0] == "inconclusive"
    assert build_report.cell(gate, gate) == "inconclusive"


def test_reduced_precision_is_labelled_not_counted_as_full():
    gate = {"measure": "power", "events": 1700, "n": 1900, "outcome": "reported", "rate": 0.9, "lower": 0.88, "upper": 0.92,
            "full_precision": False, "failed_repetitions": 0}
    assert build_report.cell(gate, gate).endswith("reduced precision")
