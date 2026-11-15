"""The one error type every broken rule raises, and the table of enforced rules.

A failure says which rule broke, what was found, what was expected and what may be
done next, in plain words. See STANDARD.md for each rule's reason and worked number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Rules a human may override. Everything else must be fixed in the plan or input.
OVERRIDABLE = frozenset({"E8", "I1", "I3", "M2"})
# Named by the spec as never overridable, even if an Override is supplied.
NEVER_OVERRIDABLE = frozenset({"Q6", "O10"})


@dataclass(frozen=True)
class RuleInfo:
    title: str
    next_steps: tuple[str, ...]


_ASK = "Ask the human or the supplied spec for the missing value; do not invent it."
_OVERRIDE = "A human may approve an Override with a reason; it is saved and shown."

RULES: dict[str, RuleInfo] = {
    "A1": RuleInfo("Run plan is missing, unknown or blank", (
        "Get the named field's value from the human or the supplied spec, then correct the plan; never invent it.",)),
    "A5": RuleInfo("Known-answer claim has no passing gate record", (
        "Run the known-answer suite on this method and attach the gate record.",
        "Report the result with known_answer_passed false.")),
    "B3": RuleInfo("Generator's learning window disagrees with the plan's", (
        "Correct the plan or the card so both state the real learning window.",)),
    "C1": RuleInfo("Result has no replay state", (
        "Rerun with the checks' repetition runner, which saves replay state.",)),
    "C4": RuleInfo("A called routine resets the random numbers", (
        "Remove the internal seeding from the routine and use the generator passed in.",)),
    "C5": RuleInfo("Master seed is not a stated integer", (
        "State a non-negative integer master seed in the plan; never use the clock.",)),
    "E1": RuleInfo("A reported number has no simulation error", (
        "Report it through a function in errors.py, which supplies the error.",)),
    "E3": RuleInfo("Run count cannot be derived", (
        "Get a positive pilot size and target error, or a certified stop rule, from the human or the supplied spec; never invent them.",)),
    "E4": RuleInfo("A rate claims zero error", (
        "Use rate_interval, which gives an exact interval.",)),
    "E5": RuleInfo("A quantile has no order-statistic interval", (
        "Use quantile_interval.",)),
    "E7": RuleInfo("A Monte Carlo p-value is zero or its counts are impossible", (
        "Use mc_pvalue, which gives (b+1)/(m+1).",)),
    "E8": RuleInfo("Failed repetitions are above the plan's maximum share", (
        "Investigate the listed failures first, using their replay state.", _OVERRIDE)),
    "F3": RuleInfo("A ratio's denominator was near zero", (
        "This repetition counts as failed with this reason; see E8 if too many fail.",)),
    "G5": RuleInfo("Chunk length is impossible for this data", (
        "State a chunk length of at least 1 and shorter than the data.",)),
    "G7": RuleInfo("A block-based plan lacks chunk or comparison lengths", (
        "Get the chunk length and comparison lengths from the human or the supplied spec; suggest_block_length can inform them, but never invent them.",)),
    "I1": RuleInfo("Generated data falls outside the stated realism limits", (
        "Change or refit the generator, without using sealed dates.",
        "If this is a deliberately simple null: " + _OVERRIDE)),
    "I3": RuleInfo("Realism would rest on kurtosis or squared-return autocorrelation alone", (
        "Add limits on a primary statistic, such as autocorrelation of absolute returns.",
        _OVERRIDE)),
    "J4": RuleInfo("Antithetic values were analysed as independent", (
        "Use antithetic_mean, which analyses pair averages.",)),
    "K1": RuleInfo("A saved result is missing a required field", (
        "Save results through Report, which writes every field.",)),
    "L6": RuleInfo("A conditional reading or the generator's name is missing", (
        "Name the generator card in the plan and save through Report.",)),
    "M2": RuleInfo("alpha(B+1) is not an integer, so the test is not exact", (
        "Choose m so alpha(m+1) is a whole number, such as 999 at 5%.", _OVERRIDE)),
    "N2": RuleInfo("Pilot runs were offered to a final estimate", (
        "Use only the final run's values; pilot_then_fixed keeps them apart.",)),
    "N8": RuleInfo("A stop rule has no passing gate record on all four families", (
        "Use pilot and fixed count instead.",
        "Evaluate the stop rule with the known-answer suite and attach the record.")),
    "O6": RuleInfo("Moment-matched values were not in independent batches", (
        "Rerun with independent batches, each matched separately, and use moment_matched_mean.",)),
    "O10": RuleInfo("Generator's probability measure is wrong for this check", (
        "Use a real_world generator; this cannot be overridden.",)),
    "Q1": RuleInfo("Check name is invalid or says only Monte Carlo", (
        "Use tool_check, luck_test, stability_check or what_if_risk.",)),
    "Q2": RuleInfo("Stability check lacks the range first or the fixed wording", (
        "Add the range before any clearing rate; save through Report.",)),
    "Q3": RuleInfo("Price-free result lacks the fixed line", (
        "Declare price_free in the plan and save through Report.",)),
    "Q4": RuleInfo("Override is incomplete, unlisted or not allowed", (
        "Supply a rule ID, reason and human approver, and list it in results.",)),
    "Q5": RuleInfo("Override not allowed for this actor", (
        "Stop and write DECISIONS_NEEDED.md; only a human can supply an override.",)),
    "Q6": RuleInfo("Sealed dates were touched", (
        "Move the learning window off the sealed dates; this cannot be overridden.",)),
    "Q7": RuleInfo("A judgement value is missing", (_ASK,)),
    "Q8": RuleInfo("Saved result was changed, truncated or made by other code", (
        "Rerun from the plan with the current code; do not edit saved results.",)),
    "Q9": RuleInfo("Opened-test-data flag is missing or its label absent", (
        "Declare uses_opened_test_data and save through Report.",)),
}


class CheckFailure(Exception):
    """A broken rule. Carries everything a person, agent or gate needs to act."""

    def __init__(self, rule_id: str, message: str, found: Any, expected: Any):
        if rule_id not in RULES:
            raise KeyError(f"unknown rule id {rule_id!r}")
        self.rule_id = rule_id
        self.message = message
        self.found = found
        self.expected = expected
        self.next_steps = RULES[rule_id].next_steps
        super().__init__(f"[{rule_id}] {message} Found: {found!r}. Expected: {expected!r}.")

    @property
    def overridable(self) -> bool:
        return self.rule_id in OVERRIDABLE

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "message": self.message, "found": repr(self.found),
                "expected": repr(self.expected), "next_steps": list(self.next_steps),
                "overridable": self.overridable}


class RepetitionFailed(CheckFailure):
    """Raised inside a repetition to count it as failed, with this reason."""


def guarded_ratio(numerator: float, denominator: float, *, min_abs_denominator: float) -> float:
    """A ratio that fails the repetition, rather than blowing up, near a zero denominator.

    The limit is the caller's to state (F3); no source gives a universal one.
    """
    if not min_abs_denominator > 0:
        raise CheckFailure("Q7", "min_abs_denominator must be a stated positive number.",
                           min_abs_denominator, "a number above 0")
    if not math.isfinite(denominator) or abs(denominator) < min_abs_denominator:
        raise RepetitionFailed("F3", "Ratio denominator near zero, so this repetition failed.",
                               denominator, f"absolute value at least {min_abs_denominator}")
    return numerator / denominator
