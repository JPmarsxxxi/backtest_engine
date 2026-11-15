"""The known-answer pass mark (SPEC section 4 and 5.5).

"Clearly" means the exact two-sided 99% binomial interval excludes the nominal rate.

- False alarms clearly above nominal: fail. Clearly below: too cautious, a pass with power shown.
- Coverage clearly below nominal: fail. Clearly above: too cautious, for the same reason.
- Anything else: pass.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .errors import exact_two_sided
from .failures import CheckFailure
from .plan import FAMILIES, PASSING
from .provenance import code_hash

CLEARLY = 0.99
MEASURES = ("false_alarm", "coverage", "power")
# Precision targets from SPEC section 5.5: largest allowed SE at the reference rate.
FALSE_ALARM_AND_COVERAGE_SE = 0.005
POWER_SE = 0.01


@dataclass(frozen=True)
class GateResult:
    measure: str
    events: int
    n: int
    nominal: float | None
    outcome: str
    rate: float
    se: float
    lower: float
    upper: float
    full_precision: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _meets_precision(measure: str, n: int, nominal: float | None) -> bool:
    if measure == "power":
        return math.sqrt(0.25 / n) <= POWER_SE + 1e-12
    return math.sqrt(nominal * (1 - nominal) / n) <= FALSE_ALARM_AND_COVERAGE_SE + 1e-12


def gate_rate(events: int, n: int, *, measure: str, nominal: float | None) -> GateResult:
    """Pass, fail or too cautious for a counted rate. Power has no pass mark, so it reports only."""
    if measure not in MEASURES:
        raise CheckFailure("A5", "Unknown known-answer measure.", measure, MEASURES)
    lower, upper = exact_two_sided(events, n, CLEARLY)
    rate = events / n
    se = math.sqrt(max(rate * (1 - rate), 1 / n**2) / n)
    if measure == "power":
        outcome = "reported"
    else:
        if nominal is None or not 0 < nominal < 1:
            raise CheckFailure("A5", "A gate needs a nominal rate.", nominal, "between 0 and 1")
        above, below = lower > nominal, upper < nominal
        if measure == "false_alarm":
            outcome = "fail" if above else "too_cautious" if below else "pass"
        else:
            outcome = "fail" if below else "too_cautious" if above else "pass"
    return GateResult(measure, int(events), int(n), nominal, outcome, rate, se, lower, upper,
                      _meets_precision(measure, n, nominal))


def certify(method: str, measure: str, by_family: dict[str, GateResult], *, seed: int) -> dict:
    """A gate record for a method. Only results at full precision on every family can pass.

    Too cautious is a pass, but its power must be read too. Reduced precision is never
    reported as full; the record says which it is.
    """
    missing = [family for family in FAMILIES if family not in by_family]
    families = {family: {**result.to_dict()} for family, result in by_family.items()}
    passed = not missing and all(f["outcome"] in PASSING and f["full_precision"] for f in families.values())
    return {"method": method, "measure": measure, "families": families, "missing_families": missing,
            "passed": passed, "seed": seed, "code_hash": code_hash()}
