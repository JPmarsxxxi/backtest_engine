"""Reports: every number has its error, every result says what it means and what made it.

A result cannot be labelled just "Monte Carlo", cannot show a number without an error,
and states its check name, plan, generator, conditional reading and data labels.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .blocks import UNAVAILABLE
from .errors import Estimate
from .failures import CheckFailure
from .plan import CHECK_NAMES, PASSING, RunGuard, RunPlan
from .provenance import code_hash
from .rng import RepetitionRun

SCHEMA_VERSION = 1
STABILITY_WORDING = ("Share of reshuffles clearing the bar. This is not the probability the edge "
                     "is real; reshuffles centre on the observed score.")
PRICE_FREE_LINE = "no prices, no costs, no capacity: not evidence a strategy makes money"
OPENED_DATA_LABEL = "Uses already-opened test data: this is not a first-time test."
REALISM_OVERRIDE_LABEL = "Generator failed realism and continued under a human-approved override."
_MONTE_CARLO_ONLY = re.compile(r"^\W*monte[\W_]*carlo\W*$", re.I)


def check_label(label: Any) -> str:
    """A label must say what was checked. "Monte Carlo" alone is refused (Q1)."""
    if not isinstance(label, str) or not label.strip() or _MONTE_CARLO_ONLY.match(label):
        raise CheckFailure("Q1", 'A result cannot be labelled only "Monte Carlo".', label,
                           "a label saying what was checked, under one of the four check names")
    return label


def conditional_reading(plan: RunPlan) -> str:
    """What a result means, and what it does not (L6)."""
    card = plan.generator_card
    name = card.name if card is not None else None
    world = f"generator {name}" if name else f"this null: {plan.randomised}"
    if plan.check_type == "what_if_risk":
        return (f"If the market behaved like generator {name}, this metric would be distributed as "
                "shown. This is not a forecast and not evidence of an edge.")
    if plan.check_type == "luck_test":
        return (f"If the world were {world}, results would be distributed as shown. This asks only "
                "whether that world could produce the result. It is not a forecast, and it does not "
                "by itself show an edge.")
    if plan.check_type == "stability_check":
        return ("This shows how much the score moves under reshuffling of this one sample. "
                "Reshuffles centre on the observed score, so it says nothing about the true edge.")
    return ("On made-up data where the answer is known, this measures whether the tool tells the "
            "truth. It says nothing about any market.")


def _content_hash(body: dict) -> str:
    clean = {key: value for key, value in body.items() if key != "content_hash"}
    canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Report:
    """Build one result. Everything goes through here, so the guards cannot be missed."""

    def __init__(self, plan: RunPlan, guard: RunGuard, *, title: str):
        if guard.plan is not plan:
            raise CheckFailure("A1", "Report and guard must use the same plan.", "two plans", "one plan")
        self.plan = plan
        self.guard = guard
        self.title = check_label(title)
        self._ranges: list[dict] = []
        self._numbers: list[dict] = []
        self._clearing: list[dict] = []
        self._runs: list[dict] = []
        self._failures: list[dict] = []
        self._blocks: dict | None = None
        self._realism: dict | None = None
        self._known_answer: dict | None = None
        self._notes: list[str] = []

    @staticmethod
    def _entry(name: str, estimate: Any, role: str) -> dict:
        if not isinstance(estimate, Estimate):
            raise CheckFailure("E1", f"Number {name} has no simulation error.", estimate,
                               "an Estimate from errors.py")
        return {"name": check_label(name), "role": role, "estimate": estimate.to_dict()}

    def add_number(self, name: str, estimate: Estimate) -> None:
        self._numbers.append(self._entry(name, estimate, "number"))

    def add_range(self, name: str, low: Estimate, high: Estimate) -> None:
        """The range of a Stability check, which is always shown first (Q2)."""
        self._ranges.append(self._entry(f"{name}: low", low, "range"))
        self._ranges.append(self._entry(f"{name}: high", high, "range"))

    def add_clearing_rate(self, name: str, estimate: Estimate) -> None:
        if self.plan.check_type != "stability_check":
            raise CheckFailure("Q2", "A clearing rate belongs only to a Stability check.",
                               self.plan.check_type, "stability_check")
        if not self._ranges:
            raise CheckFailure("Q2", "The range must come before any clearing rate.", name,
                               "add_range first")
        self._clearing.append({**self._entry(name, estimate, "clearing_rate"),
                               "wording": STABILITY_WORDING})

    def record_run(self, run: RepetitionRun) -> None:
        """Counts, failures and replay state of one run, including any pilot (C1, E8)."""
        self._runs.append({"namespace": run.namespace, "planned": run.planned,
                           "completed": run.completed, "failed": run.failed,
                           "replay": run.replay_info()})
        self._failures.extend(run.failures)

    def add_chunk_comparison(self, comparison: dict, results: dict[str, Estimate | str]) -> None:
        """Results at the chosen, half and double chunk lengths (G7)."""
        rows = {}
        for which in ("chosen", "half", "double"):
            length = comparison[which]
            result = results.get(which, UNAVAILABLE)
            if length == UNAVAILABLE or result == UNAVAILABLE:
                rows[which] = {"length": length, "result": UNAVAILABLE}
            else:
                rows[which] = {"length": length, "result": self._entry(which, result, "number")["estimate"]}
        self._blocks = rows

    def add_realism(self, realism: dict) -> None:
        self._realism = realism

    def add_known_answer(self, record: dict) -> None:
        """Attach a gate record. known_answer_passed is true only if it passes everywhere (A5)."""
        families = record.get("families") if isinstance(record, dict) else None
        if not isinstance(families, dict) or not families:
            raise CheckFailure("A5", "A known-answer record needs results by family.", record,
                               "a gate record from the known-answer suite")
        self._known_answer = record

    def note(self, text: str) -> None:
        self._notes.append(check_label(text))

    def _labels(self) -> list[str]:
        labels = []
        if self.plan.price_free:
            labels.append(PRICE_FREE_LINE)
        if self.plan.uses_opened_test_data:
            labels.append(OPENED_DATA_LABEL)
        if self._realism is not None and self._realism.get("overridden_rules"):
            labels.append(REALISM_OVERRIDE_LABEL)
        return labels

    def finish(self) -> dict:
        plan = self.plan
        if plan.check_type == "stability_check" and not self._ranges:
            raise CheckFailure("Q2", "A Stability check must show its range.", "no range", "add_range")
        if not self._runs:
            raise CheckFailure("C1", "A result must record its runs and replay state.", "no runs",
                               "record_run")
        if plan.uses_blocks and self._blocks is None:
            raise CheckFailure("G7", "A block-based result must show half and double lengths.",
                               "no comparison", "add_chunk_comparison")
        card = plan.generator_card
        known = self._known_answer
        passed = bool(known) and all(f.get("outcome") in PASSING and f.get("full_precision")
                                     for f in known["families"].values())
        body = {
            "schema_version": SCHEMA_VERSION,
            "check_name": CHECK_NAMES[plan.check_type],
            "check_type": plan.check_type,
            "title": self.title,
            "plain_question": plan.plain_question,
            "conditional_reading": conditional_reading(plan),
            "plan": plan.to_dict(),
            "generator_card": card.to_dict() if card is not None else None,
            "generator_name": card.name if card is not None else None,
            "master_seed": plan.master_seed,
            "code_hash": code_hash(),
            "actor": plan.actor,
            "numbers": [*self._ranges, *self._numbers, *self._clearing],
            "repetitions": {"planned": sum(r["planned"] for r in self._runs),
                            "completed": sum(r["completed"] for r in self._runs),
                            "failed": sum(r["failed"] for r in self._runs),
                            "runs": self._runs},
            "failures": self._failures,
            "overrides": self.guard.listing(),
            "data_labels": self._labels(),
            "chunk_comparison": self._blocks,
            "realism": self._realism,
            "known_answer_passed": passed,
            "known_answer_record": known,
            "notes": self._notes,
        }
        body = json.loads(json.dumps(body, default=_to_jsonable))
        body["content_hash"] = _content_hash(body)
        return body

    def save(self, out_dir: str | Path) -> Path:
        """Save result.json and report.txt into the given folder, and nowhere else."""
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        body = self.finish()
        path = folder / "result.json"
        path.write_text(json.dumps(body, indent=1), encoding="utf-8")
        (folder / "report.txt").write_text(render_text(body), encoding="utf-8")
        return path


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot save {type(value).__name__} in a result")


def render_text(body: dict) -> str:
    """Short plain lines for a watching human. The range comes first in a Stability check."""
    lines = [f"{body['check_name']}: {body['title']}", f"Question: {body['plain_question']}",
             f"Reading: {body['conditional_reading']}"]
    if body["generator_name"]:
        lines.append(f"Generator: {body['generator_name']}")
    reps = body["repetitions"]
    lines.append(f"Runs: {reps['completed']} finished, {reps['failed']} failed, of {reps['planned']} planned")
    for entry in body["numbers"]:
        lines.append(f"{entry['name']}: {Estimate.from_dict(entry['estimate']).text()}")
        if entry["role"] == "clearing_rate":
            lines.append(entry["wording"])
    if body["chunk_comparison"]:
        for which, row in body["chunk_comparison"].items():
            shown = row["result"] if row["result"] == UNAVAILABLE else Estimate.from_dict(row["result"]).text()
            lines.append(f"Chunk length {which} ({row['length']}): {shown}")
    for label in body["data_labels"]:
        lines.append(f"Label: {label}")
    for override in body["overrides"]:
        lines.append(f"OVERRIDE {override['rule_id']}: {override['reason']} "
                     f"(approved by {override['approved_by']})")
    lines.append(f"Seed {body['master_seed']}; code {body['code_hash'][:12]}")
    return "\n".join(lines) + "\n"
