"""Validate a saved result, for use by a gate.

    python -m mc_standard.check_results <path>

Prints PASS or FAIL with rule IDs. Exit code 0 on pass, 1 on fail, 2 on bad usage.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import Estimate
from .failures import CheckFailure
from .plan import CHECK_NAMES, FROZEN_SPEC, PASSING, RunPlan
from .provenance import code_hash
from .results import (OPENED_DATA_LABEL, PRICE_FREE_LINE, REALISM_OVERRIDE_LABEL, STABILITY_WORDING,
                      _content_hash, check_label, conditional_reading)

REQUIRED = ("schema_version", "check_name", "check_type", "title", "plain_question",
            "conditional_reading", "plan", "generator_card", "generator_name", "master_seed",
            "code_hash", "actor", "numbers", "repetitions", "failures", "overrides", "data_labels",
            "chunk_comparison", "realism", "known_answer_passed", "known_answer_record", "notes",
            "content_hash")


@dataclass(frozen=True)
class CheckOutcome:
    passed: bool
    failures: tuple[dict, ...]

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(sorted({f["rule_id"] for f in self.failures}))


def _check_body(body: dict, expected_code: str) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []
    missing = [name for name in REQUIRED if name not in body]
    if missing:
        rule = "Q4" if "overrides" in missing else "K1"
        problems.append((rule, f"Required fields are missing: {missing}"))
        if rule != "K1":
            problems.append(("K1", f"Required fields are missing: {missing}"))
        return problems
    if body["content_hash"] != _content_hash(body):
        problems.append(("Q8", "The file's contents do not match its content hash."))
    if body["code_hash"] != expected_code:
        problems.append(("Q8", "The result was made by different code from this checker's."))
    plan = None
    try:
        plan = RunPlan.from_dict(body["plan"])
    except CheckFailure as failure:
        problems.append((failure.rule_id, f"Saved plan is invalid: {failure.message}"))
    if plan is not None:
        problems += _check_against_plan(body, plan)
    problems += _check_numbers(body)
    problems += _check_counts(body, plan)
    problems += _check_overrides(body)
    return problems


def _check_against_plan(body: dict, plan: RunPlan) -> list[tuple[str, str]]:
    problems = []
    if body["check_name"] != CHECK_NAMES[plan.check_type] or body["check_type"] != plan.check_type:
        problems.append(("Q1", "Check name does not match the plan's check type."))
    if body["master_seed"] != plan.master_seed or body["actor"] != plan.actor:
        problems.append(("Q8", "Seed or actor does not match the plan."))
    if plan.price_free and PRICE_FREE_LINE not in body["data_labels"]:
        problems.append(("Q3", "Price-free result lacks the fixed line."))
    if plan.uses_opened_test_data and OPENED_DATA_LABEL not in body["data_labels"]:
        problems.append(("Q9", "Result on opened test data lacks its label."))
    if body["conditional_reading"] != conditional_reading(plan):
        problems.append(("L6", "Conditional reading is missing or changed."))
    card = plan.generator_card
    if (card.to_dict() if card else None) != body["generator_card"] \
            or (card.name if card else None) != body["generator_name"]:
        problems.append(("L6", "Generator card does not match the plan."))
    if plan.check_type == "stability_check":
        if not body["numbers"] or body["numbers"][0]["role"] != "range":
            problems.append(("Q2", "The range must come first."))
    if plan.uses_blocks and not body["chunk_comparison"]:
        problems.append(("G7", "Half and double chunk lengths are not shown."))
    share = body["repetitions"].get("failed", 0) / max(body["repetitions"].get("planned", 1), 1)
    if share > plan.max_failed_share + 1e-12 and not _override_used(body, "E8"):
        problems.append(("E8", "Failed share is above the plan's maximum, with no override listed."))
    return problems


def _override_used(body: dict, rule_id: str) -> bool:
    return any(o.get("rule_id") == rule_id and o.get("used") for o in body["overrides"])


def _check_numbers(body: dict) -> list[tuple[str, str]]:
    problems = []
    for entry in body["numbers"]:
        name = entry.get("name", "?") if isinstance(entry, dict) else "?"
        try:
            Estimate.from_dict(entry["estimate"])
            check_label(name)
        except CheckFailure as failure:
            problems.append((failure.rule_id, f"Number {name}: {failure.message}"))
        except (KeyError, TypeError) as exc:
            problems.append(("E1", f"Number {name} has no usable error: {exc}"))
        if isinstance(entry, dict) and entry.get("role") == "clearing_rate" \
                and entry.get("wording") != STABILITY_WORDING:
            problems.append(("Q2", f"Clearing rate {name} lacks the fixed wording."))
    try:
        check_label(body["title"])
    except CheckFailure as failure:
        problems.append((failure.rule_id, failure.message))
    if body["known_answer_passed"]:
        record = body["known_answer_record"]
        families = record.get("families") if isinstance(record, dict) else None
        if not isinstance(families, dict) or not families or not all(
                f.get("outcome") in PASSING and f.get("full_precision") for f in families.values()):
            problems.append(("A5", "known_answer_passed is true without a passing gate record."))
    return problems


def _check_counts(body: dict, plan: RunPlan | None) -> list[tuple[str, str]]:
    problems = []
    reps = body["repetitions"]
    runs = reps.get("runs") if isinstance(reps, dict) else None
    if not isinstance(runs, list) or not runs:
        return [("C1", "Result has no runs and no replay state.")]
    for name in ("planned", "completed", "failed"):
        if reps.get(name) != sum(r.get(name, 0) for r in runs):
            problems.append(("Q8", f"Count {name} does not add up across runs."))
    if reps.get("completed", 0) + reps.get("failed", 0) != reps.get("planned"):
        problems.append(("Q8", "Finished plus failed does not equal planned."))
    if len(body["failures"]) != reps.get("failed"):
        problems.append(("Q8", "The failure list does not match the failure count."))
    for run in runs:
        replay = run.get("replay")
        if not isinstance(replay, dict) or "master_seed" not in replay or "namespace" not in replay \
                or (run.get("completed") and not replay.get("end_state")):
            problems.append(("C1", "A run has no replay state."))
        elif plan is not None and replay["master_seed"] != plan.master_seed:
            problems.append(("Q8", "A run's seed does not match the plan's."))
    for failure in body["failures"]:
        if not isinstance(failure, dict) or not failure.get("reason") or not failure.get("replay"):
            problems.append(("C1", "A failed repetition lacks its reason or replay state."))
    return problems


def _check_overrides(body: dict) -> list[tuple[str, str]]:
    problems = []
    listed = {o.get("rule_id") for o in body["overrides"]}
    for override in body["overrides"]:
        if not (override.get("reason") and override.get("approved_by")):
            problems.append(("Q4", "An override lacks its reason or approver."))
        if body["actor"] == "agent_unattended" and override.get("provenance") != FROZEN_SPEC:
            problems.append(("Q5", "An unattended run lists an override not from the frozen spec."))
    realism = body["realism"]
    if isinstance(realism, dict):
        rules = realism.get("overridden_rules", [])
        for rule in rules:
            if rule not in listed:
                problems.append(("Q4", f"Realism was overridden for {rule}, but no override is listed."))
        if rules and REALISM_OVERRIDE_LABEL not in body["data_labels"]:
            problems.append(("Q4", "A realism override is not labelled."))
        if not rules and realism.get("passed") is not True:
            problems.append(("I1", "Realism failed with no override."))
    return problems


def check_results(path: str | Path, *, expected_code_hash: str | None = None) -> CheckOutcome:
    """Pass or fail, with rule IDs. Compares against this checker's own code by default."""
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return CheckOutcome(False, ({"rule_id": "Q8", "message": f"Cannot read result: {exc}"},))
    if not isinstance(body, dict):
        return CheckOutcome(False, ({"rule_id": "Q8", "message": "A result must be a JSON object."},))
    expected = expected_code_hash if expected_code_hash is not None else code_hash()
    try:
        problems = _check_body(body, expected)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        problems = [("Q8", f"Result structure is damaged: {type(exc).__name__}: {exc}")]
    failures = tuple({"rule_id": rule, "message": message} for rule, message in problems)
    return CheckOutcome(not failures, failures)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m mc_standard.check_results <path>")
        return 2
    outcome = check_results(argv[0])
    if outcome.passed:
        print(f"PASS {argv[0]}")
        return 0
    print(f"FAIL {argv[0]}: {', '.join(outcome.rule_ids)}")
    for failure in outcome.failures:
        print(f"  {failure['rule_id']}: {failure['message']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
