"""The run plan, overrides and the guard that decides whether a broken rule stops a run.

Every plan field is required and has no default. JSON round-trips, and a misspelt field
raises, so a typo cannot silently drop a guard.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from .failures import NEVER_OVERRIDABLE, OVERRIDABLE, RULES, CheckFailure
from .generator_card import GeneratorCard

CHECK_TYPES = ("tool_check", "luck_test", "stability_check", "what_if_risk")
CHECK_NAMES = {"tool_check": "Tool check", "luck_test": "Luck test",
               "stability_check": "Stability check", "what_if_risk": "What-if risk"}
ACTORS = ("human", "agent_assisted", "agent_unattended")
# The four known-answer families. Family 4 has two forms, and both must pass.
FAMILIES = ("tidy", "fat_tails", "slow_signals", "few_assets", "linked_assets")
PASSING = ("pass", "too_cautious")

PLAN_FIELDS = (
    "check_type", "plain_question", "randomised", "kept", "estimand", "run_count",
    "max_failed_share", "master_seed", "generator_card", "learning_window", "sealed_dates",
    "uses_blocks", "chunk_length", "comparison_lengths", "realism_limits", "stretch_length",
    "uses_opened_test_data", "price_free", "actor",
)
_TEXT_FIELDS = ("plain_question", "randomised", "kept", "estimand")
_AGENT_APPROVER = re.compile(r"\b(agent|claude|assistant|ai|llm|bot|model)\b", re.I)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _date(value: Any, field: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        raise CheckFailure("A1", f"{field} holds something that is not an ISO date.", value,
                           "YYYY-MM-DD") from None


def _window(value: Any, field: str) -> tuple[dt.date, dt.date]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CheckFailure("A1", f"{field} must be [start, end].", value, "two ISO dates")
    start, end = _date(value[0], field), _date(value[1], field)
    if end < start:
        raise CheckFailure("A1", f"{field} ends before it starts.", value, "start <= end")
    return start, end


def check_sealed(learning_window: Any, sealed_dates: Iterable[Any]) -> None:
    """Raise if a learning window touches a sealed date. Nothing can override this (Q6)."""
    if learning_window is None:
        return
    start, end = _window(learning_window, "learning_window")
    for item in sealed_dates:
        pair = item if isinstance(item, (list, tuple)) else (item, item)
        seal_start, seal_end = _window(pair, "sealed_dates")
        if start <= seal_end and seal_start <= end:
            raise CheckFailure("Q6", "Learning window touches a sealed date.",
                               {"learning_window": list(learning_window), "sealed": list(pair)},
                               "no overlap, not even one day")


def _check_run_count(run_count: Any) -> None:
    if not isinstance(run_count, dict) or "mode" not in run_count:
        raise CheckFailure("E3", "run_count must say how the count is chosen.", run_count,
                           "{mode: pilot_fixed, pilot_size, target_error} or "
                           "{mode: stop_rule, stop_rule_id, gate_record}")
    mode = run_count["mode"]
    if mode == "pilot_fixed":
        if set(run_count) != {"mode", "pilot_size", "target_error"}:
            raise CheckFailure("A1", "run_count has missing or unknown fields.", sorted(run_count),
                               ["mode", "pilot_size", "target_error"])
        pilot, target = run_count["pilot_size"], run_count["target_error"]
        if not _is_int(pilot) or pilot < 2:
            raise CheckFailure("E3", "Pilot size must be a whole number of at least 2.", pilot, ">= 2")
        if not isinstance(target, (int, float)) or isinstance(target, bool) \
                or not target > 0 or not math.isfinite(target):
            raise CheckFailure("E3", "Target error must be a positive number.", target, "> 0")
    elif mode == "stop_rule":
        if set(run_count) != {"mode", "stop_rule_id", "gate_record"}:
            raise CheckFailure("N8", "A stop rule needs its ID and a gate record.", sorted(run_count),
                               ["mode", "stop_rule_id", "gate_record"])
        check_stop_rule_certified(run_count["stop_rule_id"], run_count["gate_record"])
    else:
        raise CheckFailure("E3", "Unknown run_count mode.", mode, ("pilot_fixed", "stop_rule"))


def check_stop_rule_certified(stop_rule_id: Any, record: Any) -> None:
    """A stop rule counts only with a passing coverage gate on all four families (N8)."""
    if not isinstance(stop_rule_id, str) or not stop_rule_id.strip():
        raise CheckFailure("N8", "Stop rule has no ID.", stop_rule_id, "a named rule")
    outcomes = record.get("families") if isinstance(record, dict) else None
    if not isinstance(outcomes, dict) or record.get("method") != stop_rule_id:
        raise CheckFailure("N8", "Stop rule has no gate record of its own.", stop_rule_id,
                           "a gate record for this rule")
    bad = {family: outcomes.get(family, {}).get("outcome") if isinstance(outcomes.get(family), dict)
           else None for family in FAMILIES}
    bad = {family: outcome for family, outcome in bad.items()
           if outcome not in PASSING or outcomes[family].get("measure") != "coverage"
           or not outcomes[family].get("full_precision")}
    if bad:
        raise CheckFailure("N8", "Stop rule has not passed coverage on every family at full precision.",
                           bad, f"pass or too_cautious on all of {FAMILIES}")


class RunPlan:
    """Everything decided before a run. Missing, unknown or blank fields raise (A1)."""

    __slots__ = PLAN_FIELDS

    def __init__(self, **fields: Any):
        missing = [name for name in PLAN_FIELDS if name not in fields]
        unknown = sorted(set(fields) - set(PLAN_FIELDS))
        if missing or unknown:
            raise CheckFailure("A1", "Run plan has missing or unknown fields.",
                               {"missing": missing, "unknown": unknown}, list(PLAN_FIELDS))
        card = fields["generator_card"]
        if isinstance(card, dict):
            fields = {**fields, "generator_card": GeneratorCard.from_dict(card)}
        elif card is not None and not isinstance(card, GeneratorCard):
            raise CheckFailure("A1", "generator_card must be a card or null.", card, "GeneratorCard")
        for name in PLAN_FIELDS:
            object.__setattr__(self, name, fields[name])
        self._validate()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("A RunPlan is frozen. Make a new plan instead.")

    def _validate(self) -> None:
        if self.check_type not in CHECK_TYPES:
            raise CheckFailure("Q1", "Unknown check type.", self.check_type, CHECK_TYPES)
        if self.actor not in ACTORS:
            raise CheckFailure("Q5", "actor must be declared.", self.actor, ACTORS)
        for name in _TEXT_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CheckFailure("A1", f"Plan field {name} is blank.", value, "plain words")
        _check_run_count(self.run_count)
        self._validate_failed_share()
        if not _is_int(self.master_seed) or self.master_seed < 0:
            raise CheckFailure("C5", "master_seed must be a stated non-negative integer.",
                               self.master_seed, "for example 20261109; never the clock")
        self._validate_dates()
        self._validate_generator()
        self._validate_blocks()
        for name, rule in (("uses_opened_test_data", "Q9"), ("price_free", "Q3")):
            if not isinstance(getattr(self, name), bool):
                raise CheckFailure(rule, f"{name} must be true or false.", getattr(self, name), "bool")

    def _validate_failed_share(self) -> None:
        share = self.max_failed_share
        if share is None or not isinstance(share, (int, float)) or isinstance(share, bool) \
                or not 0 <= share <= 1:
            raise CheckFailure("Q7", "max_failed_share must come from the human or the spec.", share,
                               "a stated share from 0 to 1, with no default")

    def _validate_dates(self) -> None:
        if not isinstance(self.sealed_dates, (list, tuple)):
            raise CheckFailure("A1", "sealed_dates must be a list; use [] if none are declared.",
                               self.sealed_dates, "a list of dates or [start, end] pairs")
        check_sealed(self.learning_window, self.sealed_dates)
        card = self.generator_card
        if card is not None and card.learning_window is not None:
            check_sealed(card.learning_window, self.sealed_dates)
            declared = list(self.learning_window) if self.learning_window is not None else None
            if declared != list(card.learning_window):
                raise CheckFailure("B3", "Card and plan disagree on the learning window.",
                                   {"card": list(card.learning_window), "plan": declared},
                                   "the same window in both")

    def _validate_generator(self) -> None:
        card = self.generator_card
        if self.check_type == "what_if_risk" and card is None:
            raise CheckFailure("L6", "What-if risk is conditional on a named generator.", None,
                               "a generator card")
        if card is None:
            if self.realism_limits is not None or self.stretch_length is not None:
                raise CheckFailure("A1", "Realism fields apply only when a generator is used.",
                                   (self.realism_limits, self.stretch_length), "null with no generator")
            return
        if self.check_type in ("luck_test", "what_if_risk") and card.measure == "risk_neutral":
            raise CheckFailure("O10", "A risk-neutral generator cannot be used in this check.",
                               {"check_type": self.check_type, "generator": card.name},
                               "a real_world generator")
        if self.check_type == "tool_check" and self.realism_limits is None \
                and self.stretch_length is None:
            return  # Made-up data with a known answer has no real data to resemble.
        if self.realism_limits is None or self.stretch_length is None:
            raise CheckFailure("Q7", "Realism limits and stretch length must come from the human or "
                                     "the spec.", (self.realism_limits, self.stretch_length),
                               "user-stated limits; no defaults")
        if not isinstance(self.realism_limits, dict) or not self.realism_limits:
            raise CheckFailure("Q7", "Realism limits must name at least one statistic.",
                               self.realism_limits, "{statistic: [low, high]}")
        for name, limit in self.realism_limits.items():
            if not (isinstance(limit, (list, tuple)) and len(limit) == 2 and limit[0] <= limit[1]):
                raise CheckFailure("Q7", f"Realism limit for {name} is not [low, high].", limit,
                                   "[low, high] with low <= high")
        if not _is_int(self.stretch_length) or self.stretch_length < 2:
            raise CheckFailure("Q7", "stretch_length must be a stated whole number.",
                               self.stretch_length, ">= 2")

    def _validate_blocks(self) -> None:
        if not isinstance(self.uses_blocks, bool):
            raise CheckFailure("A1", "uses_blocks must be true or false.", self.uses_blocks, "bool")
        if self.check_type == "stability_check" and not self.uses_blocks:
            raise CheckFailure("G7", "A Stability check resamples chunks, so it needs a length.",
                               self.uses_blocks, "uses_blocks true")
        if not self.uses_blocks:
            if self.chunk_length is not None or self.comparison_lengths is not None:
                raise CheckFailure("A1", "Chunk fields apply only to block-based plans.",
                                   (self.chunk_length, self.comparison_lengths), "null")
            return
        if not _is_int(self.chunk_length) or self.chunk_length < 1:
            raise CheckFailure("G7", "chunk_length must be stated; it has no default.",
                               self.chunk_length, "a whole number of at least 1")
        lengths = self.comparison_lengths
        if not isinstance(lengths, (list, tuple)) or not lengths \
                or not all(_is_int(x) and x >= 1 for x in lengths):
            raise CheckFailure("G7", "comparison_lengths must be stated.", lengths,
                               "a list of whole numbers, such as half and double")

    def to_dict(self) -> dict:
        data = {name: getattr(self, name) for name in PLAN_FIELDS}
        if self.generator_card is not None:
            data["generator_card"] = self.generator_card.to_dict()
        return json.loads(json.dumps(data))

    @classmethod
    def from_dict(cls, data: dict) -> "RunPlan":
        if not isinstance(data, dict):
            raise CheckFailure("A1", "A run plan must be a JSON object.", type(data).__name__, "object")
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "RunPlan":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckFailure("A1", "Run plan is not valid JSON.", str(exc), "valid JSON") from None
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "RunPlan":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RunPlan) and self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return f"RunPlan({self.to_dict()!r})"


CREATED_IN_RUN = "created_in_run"
FROZEN_SPEC = "frozen_spec"


class Override:
    """A person's approval to continue past one broken rule. Blank parts raise (Q4)."""

    __slots__ = ("rule_id", "reason", "approved_by", "provenance", "spec_sha256")

    def __init__(self, rule_id: str, reason: str, approved_by: str):
        for name, value in (("reason", reason), ("approved_by", approved_by), ("rule_id", rule_id)):
            if not isinstance(value, str) or not value.strip():
                raise CheckFailure("Q4", f"Override {name} is blank.", value, "plain words")
        if rule_id not in RULES:
            raise CheckFailure("Q4", "Override names an unknown rule.", rule_id, "a rule in STANDARD.md")
        if _AGENT_APPROVER.search(approved_by):
            raise CheckFailure("Q5", "An agent cannot approve an override.", approved_by,
                               "a named human")
        for name, value in (("rule_id", rule_id), ("reason", reason), ("approved_by", approved_by),
                            ("provenance", CREATED_IN_RUN), ("spec_sha256", None)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("An Override is frozen.")

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__}


def load_frozen_spec(path: str | Path) -> tuple[RunPlan, tuple[Override, ...]]:
    """Load a human-supplied spec: {"plan": {...}, "overrides": [...]}.

    Overrides loaded here are the only kind an unattended agent's run accepts (Q5). This
    guards against mistakes. It is not tamper-proofing, which is why overrides are also
    listed for the human in the report and in machine-readable results.
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckFailure("A1", "Frozen spec is not valid JSON.", str(exc), "valid JSON") from None
    if not isinstance(data, dict) or set(data) != {"plan", "overrides"}:
        found = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise CheckFailure("A1", "Frozen spec has missing or unknown fields.", found,
                           ["overrides", "plan"])
    overrides = []
    for item in data["overrides"]:
        if not isinstance(item, dict) or set(item) != {"rule_id", "reason", "approved_by"}:
            raise CheckFailure("Q4", "Frozen override has missing or unknown fields.", item,
                               ["approved_by", "reason", "rule_id"])
        override = Override(item["rule_id"], item["reason"], item["approved_by"])
        object.__setattr__(override, "provenance", FROZEN_SPEC)
        object.__setattr__(override, "spec_sha256", digest)
        overrides.append(override)
    return RunPlan.from_dict(data["plan"]), tuple(overrides)


class RunGuard:
    """Decides whether a broken rule stops the run, and remembers every override.

    Without an override, a failure stops the run. Under agent_unattended, overrides made
    during the run are refused outright. Where an output folder is given, a stop saves
    stopped_run.json, and an unattended stop also writes DECISIONS_NEEDED.md.

    Run the work inside ``with guard:`` so every way of stopping is written down, not only
    stops that pass through enforce: a rule failure raised directly by any check, an
    interruption, or an unexpected error. The exception still propagates.
    """

    def __init__(self, plan: RunPlan, overrides: Iterable[Override], *,
                 out_dir: str | Path | None):
        self.plan = plan
        self.overrides = tuple(overrides)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.used: list[dict] = []
        for override in self.overrides:
            if not isinstance(override, Override):
                raise CheckFailure("Q4", "Overrides must be Override objects.", override, "Override")
            if plan.actor == "agent_unattended" and override.provenance != FROZEN_SPEC:
                self.stop(CheckFailure("Q5", "An unattended agent cannot use an override made "
                                             "during the run.", override.to_dict(),
                                       "an override loaded with load_frozen_spec"))

    def _record_stop(self, failure: BaseException) -> None:
        if self.out_dir is None or getattr(failure, "_mc_stop_recorded", False):
            return
        from .decisions import save_stopped_run, write_decisions_needed
        save_stopped_run(failure, self.plan, self.out_dir)
        if self.plan.actor == "agent_unattended":
            write_decisions_needed(failure, self.out_dir)
        try:
            failure._mc_stop_recorded = True  # Recorded once, even if it passes through two guards.
        except AttributeError:
            pass

    def stop(self, failure: CheckFailure) -> None:
        """Raise, after saving what happened to the output folder, if one was given."""
        self._record_stop(failure)
        raise failure

    def __enter__(self) -> "RunGuard":
        return self

    def __exit__(self, kind, error, traceback) -> bool:
        if error is not None:
            self._record_stop(error)
        return False  # Never swallow the error.

    def enforce(self, failure: CheckFailure) -> Override:
        """Stop the run unless an allowed override covers this rule; return that override."""
        rule = failure.rule_id
        if rule in NEVER_OVERRIDABLE or rule not in OVERRIDABLE:
            self.stop(failure)
        for override in self.overrides:
            if override.rule_id == rule:
                self.used.append({**override.to_dict(), "found": repr(failure.found)})
                return override
        self.stop(failure)
        raise failure  # stop always raises; this line is for readers and type checkers.

    def listing(self) -> list[dict]:
        used_rules = {item["rule_id"] for item in self.used}
        return [{**o.to_dict(), "used": o.rule_id in used_rules} for o in self.overrides]
