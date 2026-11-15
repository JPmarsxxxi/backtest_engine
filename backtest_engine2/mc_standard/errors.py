"""Simulation error for every kind of reported number (STANDARD.md section E).

Every function returns an Estimate. An Estimate cannot exist without an error, so a
number without one cannot reach a report. Functions do not take default sampling or
confidence values, because those are choices the caller must state.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .failures import CheckFailure

TOO_FEW = "too_few_runs"
KINDS = ("mean", "rate", "quantile", "p_value", "bias", "empirical_se", "other")


@dataclass(frozen=True)
class Estimate:
    kind: str
    value: float | None
    se: float | None
    lower: float | None
    upper: float | None
    confidence: float | None
    n: int
    status: str
    method: str

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise CheckFailure("E1", "Unknown kind of number.", self.kind, KINDS)
        if self.status == TOO_FEW:
            if self.value is not None and self.lower is None and self.upper is None:
                raise CheckFailure("E1", "Too few runs cannot carry a precise value with no limits.",
                                   self.value, "no value, or a value with its limits")
            return
        if self.status != "ok":
            raise CheckFailure("E1", "Unknown status.", self.status, ("ok", TOO_FEW))
        if self.value is None or not math.isfinite(self.value):
            raise CheckFailure("E1", "A number must be finite.", self.value, "a finite number")
        has_interval = self.lower is not None and self.upper is not None
        if self.kind == "quantile" and not (has_interval and self.method == "order_statistic"):
            raise CheckFailure("E5", "A quantile needs an order-statistic interval.",
                               (self.method, self.lower, self.upper), "quantile_interval output")
        if self.kind == "rate" and not has_interval and (self.se is None or self.se <= 0):
            raise CheckFailure("E4", "A rate cannot claim zero error.", self.se,
                               "an exact interval from rate_interval")
        if self.kind == "p_value" and self.value <= 0:
            raise CheckFailure("E7", "A Monte Carlo p-value is never zero.", self.value,
                               "(b+1)/(m+1), which is above 0")
        if self.se is None and not has_interval:
            raise CheckFailure("E1", "A number needs an SE or an interval.",
                               (self.se, self.lower, self.upper), "an SE or an interval")
        if self.se is not None and (not math.isfinite(self.se) or self.se < 0):
            raise CheckFailure("E1", "An SE must be a finite non-negative number.", self.se,
                               "a finite number at or above 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Estimate":
        return cls(**data)

    def text(self) -> str:
        """Plain text with no more digits than the error justifies (E1)."""
        if self.status == TOO_FEW:
            bounds = _bounds_text(self.lower, self.upper, self.confidence)
            return f"too few runs (n={self.n}){bounds}"
        width = self.se if self.se else (self.upper - self.lower) / 4
        decimals = max(0, -math.floor(math.log10(width))) if width > 0 else 6
        value = f"{self.value:.{decimals}f}"
        if self.se is not None:
            return f"{value} (SE {self.se:.{decimals}f}, n={self.n})"
        return f"{value}{_bounds_text(self.lower, self.upper, self.confidence)} (n={self.n})"


def _bounds_text(lower, upper, confidence) -> str:
    if lower is None and upper is None:
        return ""
    low = "no lower limit" if lower is None else f"{lower:.4g}"
    high = "no upper limit" if upper is None else f"{upper:.4g}"
    return f", {confidence:.0%} interval {low} to {high}"


def _clean(values) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    if not np.all(np.isfinite(array)):
        raise CheckFailure("E8", "Infinite or NaN values must be counted as failed, not averaged.",
                           int(np.sum(~np.isfinite(array))), "only finite values here")
    return array


def _check_confidence(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise CheckFailure("A1", "Confidence must be between 0 and 1.", confidence, "for example 0.95")
    return float(confidence)


def _normal_interval(mean: float, se: float, confidence: float) -> tuple[float, float]:
    z = stats.norm.ppf(0.5 + confidence / 2)
    return mean - z * se, mean + z * se


def mean_error(values, *, sampling: str, confidence: float) -> Estimate:
    """An average with SE = sd/sqrt(n). Refuses samples whose values are not independent."""
    if sampling == "antithetic":
        raise CheckFailure("J4", "Antithetic values are paired, so sd/sqrt(n) is wrong.", sampling,
                           "antithetic_mean(first, second)")
    if sampling == "moment_matched":
        raise CheckFailure("O6", "Moment-matched values are dependent, so sd/sqrt(n) is wrong.",
                           sampling, "moment_matched_mean(batch_means)")
    if sampling != "plain":
        raise CheckFailure("E1", "Unknown sampling.", sampling,
                           ("plain", "antithetic", "moment_matched"))
    return _mean_of(_clean(values), confidence, "sd/sqrt(n)")


def _mean_of(array: np.ndarray, confidence: float, method: str) -> Estimate:
    _check_confidence(confidence)
    n = array.size
    if n < 2:
        return Estimate("mean", None, None, None, None, confidence, n, TOO_FEW, method)
    mean, se = float(array.mean()), float(array.std(ddof=1) / math.sqrt(n))
    lower, upper = _normal_interval(mean, se, confidence)
    return Estimate("mean", mean, se, lower, upper, confidence, n, "ok", method)


def antithetic_mean(first, second, *, confidence: float) -> Estimate:
    """Average of antithetic pairs, analysed as pair averages (J4, O5). n counts pairs."""
    a, b = _clean(first), _clean(second)
    if a.size != b.size:
        raise CheckFailure("J4", "Antithetic pairs must match one to one.", (a.size, b.size),
                           "equal lengths")
    return _mean_of((a + b) / 2, confidence, "pair averages")


def moment_matched_mean(batch_means, *, confidence: float) -> Estimate:
    """Average over independent batches, each matched separately (O6). n counts batches."""
    means = _clean(batch_means)
    if means.size < 2:
        raise CheckFailure("O6", "One moment-matched batch has no error estimate.", means.size,
                           "at least 2 independent batches")
    return _mean_of(means, confidence, "independent matched batches")


def exact_two_sided(events: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval with confidence split between both tails."""
    _check_counts(events, n)
    alpha = 1 - _check_confidence(confidence)
    lower = 0.0 if events == 0 else float(stats.beta.ppf(alpha / 2, events, n - events + 1))
    upper = 1.0 if events == n else float(stats.beta.ppf(1 - alpha / 2, events + 1, n - events))
    return lower, upper


def _check_counts(events: int, n: int) -> None:
    if not (isinstance(n, (int, np.integer)) and isinstance(events, (int, np.integer))
            and n >= 1 and 0 <= events <= n):
        raise CheckFailure("E4", "Rate counts are impossible.", (events, n), "0 <= events <= n, n >= 1")


def rate_interval(events: int, n: int, *, confidence: float) -> Estimate:
    """A rate with its exact interval. Zero events gives [0, about 3/n] at 95% (E4).

    At zero events there is only one direction to be wrong in, so all of alpha goes on
    the open side: upper = 1 - alpha^(1/n). That is the bound Owen 2.4 derives. The same
    applies, mirrored, at n events. Both are labelled too few runs: an interval is shown
    and no precise value is claimed.
    """
    _check_counts(events, n)
    alpha = 1 - _check_confidence(confidence)
    value = events / n
    if events == 0:
        return Estimate("rate", value, None, 0.0, 1 - alpha ** (1 / n), confidence, n, TOO_FEW, "exact")
    if events == n:
        return Estimate("rate", value, None, alpha ** (1 / n), 1.0, confidence, n, TOO_FEW, "exact")
    lower, upper = exact_two_sided(events, n, confidence)
    return Estimate("rate", value, math.sqrt(value * (1 - value) / n), lower, upper, confidence, n,
                    "ok", "exact")


def quantile_indices(n: int, p: float, confidence: float) -> tuple[int, int]:
    """1-based order-statistic positions L and R, Owen Algorithm 2.1."""
    alpha = 1 - _check_confidence(confidence)
    if not 0 < p < 1 or n < 1:
        raise CheckFailure("E5", "Quantile level or count is impossible.", (p, n), "0 < p < 1, n >= 1")
    lower = int(stats.binom.ppf(alpha / 2, n, p))
    if stats.binom.cdf(lower, n, p) <= alpha / 2:
        lower += 1
    return lower, int(stats.binom.ppf(1 - alpha / 2, n, p)) + 1


def quantile_interval(values, p: float, *, confidence: float) -> Estimate:
    """A sample quantile with its order-statistic interval (E5, Owen Algorithm 2.1)."""
    ordered = np.sort(_clean(values))
    n = ordered.size
    lower_pos, upper_pos = quantile_indices(n, p, confidence)
    value = float(ordered[max(math.ceil(n * p) - 1, 0)])
    lower = None if lower_pos < 1 else float(ordered[lower_pos - 1])
    upper = None if upper_pos > n else float(ordered[upper_pos - 1])
    status = TOO_FEW if lower is None or upper is None else "ok"
    if lower is None and upper is None:
        value = None
    return Estimate("quantile", value, None, lower, upper, confidence, n, status, "order_statistic")


def mc_pvalue_se(p: float, m: int) -> float:
    """SE of a Monte Carlo p-value: sqrt(p(1-p)/m). MacKinnon's 0.0219, 0.0069, 0.0022."""
    return math.sqrt(p * (1 - p) / m)


def mc_pvalue(exceedances: int, simulations: int) -> Estimate:
    """(b+1)/(m+1): never zero (E7). Rank-based, so it assumes no shape (M6)."""
    if not (isinstance(simulations, (int, np.integer)) and isinstance(exceedances, (int, np.integer))
            and simulations >= 1 and 0 <= exceedances <= simulations):
        raise CheckFailure("E7", "Monte Carlo p-value counts are impossible.",
                           (exceedances, simulations), "0 <= b <= m, m >= 1")
    value = (exceedances + 1) / (simulations + 1)
    return Estimate("p_value", value, mc_pvalue_se(value, simulations), None, None, None,
                    int(simulations), "ok", "(b+1)/(m+1)")


def mc_test_decision(exceedances: int, simulations: int, *, alpha: float) -> bool:
    """Reject or not. The test is exact only if alpha(m+1) is a whole number (M2)."""
    slots = alpha * (simulations + 1)
    if abs(slots - round(slots)) > 1e-9:
        raise CheckFailure("M2", "alpha(m+1) is not a whole number, so the test is not exact.",
                           (alpha, simulations), "for example alpha 0.05 with m = 999")
    return mc_pvalue(exceedances, simulations).value <= alpha + 1e-12


def bias_error(estimates, *, truth: float, confidence: float) -> Estimate:
    """Bias against a known truth, with SE sqrt(var/n_sim) (E2)."""
    mean = _mean_of(_clean(estimates), confidence, "sqrt(var/n_sim)")
    if mean.status != "ok":
        return Estimate("bias", None, None, None, None, confidence, mean.n, TOO_FEW, mean.method)
    return Estimate("bias", mean.value - truth, mean.se, mean.lower - truth, mean.upper - truth,
                    confidence, mean.n, "ok", mean.method)


def empirical_se_error(estimates) -> Estimate:
    """Spread of estimates, with SE EmpSE/sqrt(2(n-1)), which assumes normal estimates (E2)."""
    array = _clean(estimates)
    n = array.size
    method = "EmpSE/sqrt(2(n-1))"
    if n < 2:
        return Estimate("empirical_se", None, None, None, None, None, n, TOO_FEW, method)
    spread = float(array.std(ddof=1))
    return Estimate("empirical_se", spread, spread / math.sqrt(2 * (n - 1)), None, None, None, n,
                    "ok", method)


def _positive(target_se: float) -> float:
    if not (isinstance(target_se, (int, float)) and target_se > 0 and math.isfinite(target_se)):
        raise CheckFailure("E3", "Target error must be a positive number.", target_se, "above 0")
    return float(target_se)


def runs_for_rate(p: float, target_se: float) -> int:
    """Runs for a rate's SE to reach a target: p(1-p)/se^2. 1,900 at 95%, 10,000 at 50% (E3)."""
    target = _positive(target_se)
    if not 0 <= p <= 1:
        raise CheckFailure("E3", "A rate must be between 0 and 1.", p, "0 to 1")
    return max(1, math.ceil(p * (1 - p) / target**2 - 1e-9))


def runs_for_mean(sd: float, target_se: float) -> int:
    """Runs for an average's SE to reach a target: (sd/se)^2 (E3)."""
    target = _positive(target_se)
    if not (math.isfinite(sd) and sd >= 0):
        raise CheckFailure("E3", "A standard deviation must be finite and non-negative.", sd, ">= 0")
    return max(2, math.ceil((sd / target) ** 2 - 1e-9))
