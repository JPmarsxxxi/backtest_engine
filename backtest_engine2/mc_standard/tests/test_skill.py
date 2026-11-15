"""Acceptance 36, 43 and docs-match-code checks on SKILL.md and RUNBOOK_NOTES.md."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from mc_standard import RunPlan
from mc_standard.failures import RULES
from mc_standard.plan import CHECK_TYPES, PLAN_FIELDS
from mc_standard.tests.refresh_skill import SOURCE, defines, refreshed

PACKAGE = Path(__file__).resolve().parents[1]
SKILL = (PACKAGE / "SKILL.md").read_text(encoding="utf-8")
STANDARD = (PACKAGE / "STANDARD.md").read_text(encoding="utf-8")
RUNBOOK = (PACKAGE / "RUNBOOK_NOTES.md").read_text(encoding="utf-8")


def _enforced_ids() -> set[str]:
    ids = set()
    for line in STANDARD.splitlines():
        if line.startswith("**Enforced:**"):
            ids |= set(re.findall(r"`([A-Z]\d+)`", line))
    return ids


def test_every_enforced_standard_rule_appears_in_skill_and_is_real():
    for rule_id in _enforced_ids():
        assert re.search(rf"\| {rule_id} \|", SKILL), rule_id
        assert rule_id in RULES, rule_id


def test_every_code_rule_is_in_standard_and_skill():
    headings = set(re.findall(r"(?m)^### ([A-Z]\d+)\. ", STANDARD))
    for rule_id in RULES:
        assert rule_id in headings, rule_id
        assert re.search(rf"\| {rule_id} \|", SKILL), rule_id


def test_every_source_reference_resolves_to_its_symbol():
    references = SOURCE.findall(SKILL)
    assert len(references) >= 20
    for relative, line, symbol in references:
        lines = (PACKAGE / relative).read_text(encoding="utf-8").splitlines()
        assert defines(lines[int(line) - 1], symbol), (relative, line, symbol)
    assert len(re.findall(r"source: ", SKILL)) == len(references)


def test_a_longer_name_sharing_the_prefix_is_not_a_match():
    assert not defines("def replay_key(master_seed: int) -> dict:", "def replay")
    assert not defines("def mc_pvalue_se(p, m):", "def mc_pvalue")
    assert defines("def replay(fn, *, master_seed):", "def replay")
    assert defines("    class RunGuard:", "class RunGuard")


def test_skill_is_up_to_date_with_code():
    assert refreshed(SKILL) == SKILL, "run python -m mc_standard.tests.refresh_skill"


def test_every_plan_field_is_explained():
    for field in PLAN_FIELDS:
        assert f"| `{field}` |" in SKILL, field


def test_worked_plans_are_valid_one_per_check_type():
    plans = [RunPlan.from_json(block) for block in re.findall(r"```json plan\n(.*?)```", SKILL, re.S)]
    assert sorted(plan.check_type for plan in plans) == sorted(CHECK_TYPES)


def test_worked_run_actually_runs(tmp_path):
    code = re.search(r"```python example\n(.*?)```", SKILL, re.S).group(1)
    script = tmp_path / "run_example.py"
    script.write_text(code, encoding="utf-8")
    out = tmp_path / "out"
    run = subprocess.run([sys.executable, str(script), str(out)], capture_output=True, text=True,
                         cwd=PACKAGE.parent, env={**__import__("os").environ, "PYTHONPATH": str(PACKAGE.parent)})
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "True"
    assert (out / "result.json").exists()


def test_skill_has_required_parts():
    for part in ("## When to load", "## What you'll find here", "Which check answers which question",
                 "never do", "Never approve an override", "Never invent a plan value", "sealed dates",
                 "evidence of an edge"):
        assert part in SKILL, part


def test_runbook_notes_list_every_routine_part():
    for part in ("ROUTINE_PROMPT.md", "RUNBOOK.md", "prep.py", "gate.py", "tools/launch.py", "lib/score.py",
                 "specs/README.md"):
        assert part in RUNBOOK, part
    assert "allowlist" in RUNBOOK.lower()
