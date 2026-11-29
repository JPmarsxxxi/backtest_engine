"""Does generated data resemble real data, by limits the user states? (STANDARD.md section I)

Works for any data type: a statistic is any function of a 1-D series. Limits have no
default because no source gives universal ones. Kurtosis and squared-return autocorrelation
may be shown, but cannot decide a pass (I3, I4, O11). Passing means "not disproved", not
"realistic" (I2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from .failures import CheckFailure
from .plan import RunGuard

UNAVAILABLE = "unavailable"
_MIN_MAXIMA = 10


@dataclass(frozen=True)
class RealismStat:
    name: str
    function: Callable[[np.ndarray], float | dict]
    secondary: bool


def _autocorrelation(x: np.ndarray, lag: int) -> float:
    if lag < 1 or x.size <= lag + 1:
        raise ValueError("series too short for this lag")
    a, b = x[:-lag] - x.mean(), x[lag:] - x.mean()
    denominator = float(np.dot(x - x.mean(), x - x.mean()))
    if denominator <= 0:
        raise ValueError("series does not vary")
    return float(np.dot(a, b) / denominator)


def abs_return_autocorr(lag: int) -> RealismStat:
    """Autocorrelation of absolute returns at a stated lag (primary, Cont 5.3)."""
    return RealismStat(f"abs_return_autocorr_lag{lag}", lambda x: _autocorrelation(np.abs(x), lag), False)


def squared_return_autocorr(lag: int) -> RealismStat:
    """Autocorrelation of squared returns. Shown only: unreliable under heavy tails (I4)."""
    return RealismStat(f"squared_return_autocorr_lag{lag}", lambda x: _autocorrelation(x**2, lag), True)


def kurtosis_stat() -> RealismStat:
    """Excess kurtosis. Shown only: not numerically stable under heavy tails (I3, O11)."""
    return RealismStat("excess_kurtosis", lambda x: float(stats.kurtosis(x)), True)


def gain_loss_asymmetry(tail_share: float) -> RealismStat:
    """Size of the loss quantile over the gain quantile at a stated tail share (I1).

    Above 1 means losses are larger than gains of the same rarity, which is Cont's asymmetry.
    """
    def compute(x: np.ndarray) -> float:
        if x.size * tail_share < 1:
            raise ValueError("series too short for this tail share")
        gain = float(np.quantile(x, 1 - tail_share))
        if gain <= 0:
            raise ValueError("gain quantile is not positive")
        return abs(float(np.quantile(x, tail_share))) / gain
    return RealismStat(f"gain_loss_asymmetry_{tail_share:g}", compute, False)


def _gev_shape_and_se(maxima: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood GEV shape with SE from the observed information (Cont 4.2).

    The maxima are divided by their own standard deviation first: the shape does not depend on the scale, but
    scipy's fit stalls on small numbers (daily or hourly returns near 0.005 gave a shape of about 0.77 for normal and
    t(3) data alike; found 2026-11-21 by the routine's tail realism check)."""
    sd = float(np.std(maxima))
    if sd > 0:
        maxima = np.asarray(maxima, dtype=float) / sd
    c, loc, scale = stats.genextreme.fit(maxima)
    params = np.array([c, loc, scale])
    steps = np.maximum(np.abs(params) * 1e-3, 1e-4)

    def nll(p: np.ndarray) -> float:
        return stats.genextreme.nnlf(tuple(p), maxima)

    hessian = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            di, dj = np.eye(3)[i] * steps[i], np.eye(3)[j] * steps[j]
            hessian[i, j] = hessian[j, i] = (
                nll(params + di + dj) - nll(params + di - dj)
                - nll(params - di + dj) + nll(params - di - dj)) / (4 * steps[i] * steps[j])
    try:
        covariance = np.linalg.inv(hessian)
        variance = covariance[0, 0]
    except np.linalg.LinAlgError:
        variance = float("nan")
    # scipy's c is minus the shape xi in Cont's parametrisation.
    return -float(c), float(np.sqrt(variance)) if variance > 0 else float("nan")


def tail_index(block_length: int, confidence: float) -> RealismStat:
    """Tail index with interval, from block maxima of absolute values (Cont 4.2).

    Fits a generalised extreme value law to the largest absolute value in each block.
    Shape xi above 0 means a heavy tail with index 1/xi. A shape at or below 0, or an
    interval crossing 0, means no finite upper limit on the index can be claimed.
    """
    def compute(x: np.ndarray) -> dict:
        blocks = x.size // block_length
        if blocks < _MIN_MAXIMA:
            raise ValueError(f"needs at least {_MIN_MAXIMA} blocks of {block_length}")
        maxima = np.abs(x[:blocks * block_length]).reshape(blocks, block_length).max(axis=1)
        xi, se = _gev_shape_and_se(maxima)
        z = stats.norm.ppf(0.5 + confidence / 2)
        value = 1 / xi if xi > 0 else float("inf")
        if not np.isfinite(se):
            return {"value": value, "lower": None, "upper": None, "xi": xi, "confidence": confidence}
        low_xi, high_xi = xi - z * se, xi + z * se
        lower = 1 / high_xi if high_xi > 0 else None
        upper = 1 / low_xi if low_xi > 0 else None
        return {"value": value, "lower": lower, "upper": upper, "xi": xi, "confidence": confidence}
    return RealismStat(f"tail_index_block{block_length}", compute, False)


def at_time_scale(stat: RealismStat, scale: int) -> RealismStat:
    """Apply a statistic after summing into non-overlapping steps of a stated size (I5)."""
    if scale < 1:
        raise CheckFailure("A1", "Time scale must be a whole number of at least 1.", scale, ">= 1")

    def compute(x: np.ndarray) -> float | dict:
        steps = x.size // scale
        return stat.function(x[:steps * scale].reshape(steps, scale).sum(axis=1))
    return RealismStat(f"{stat.name}_scale{scale}", compute, stat.secondary)


def _value(result: float | dict) -> float:
    return float(result["value"]) if isinstance(result, dict) else float(result)


def _safely(stat: RealismStat, series: np.ndarray) -> float | dict | None:
    try:
        return stat.function(series)
    except ValueError:
        return None


def stretch_wobble(stat: RealismStat, real: np.ndarray, stretch_length: int) -> dict | str:
    """Min, median and max of a statistic across non-overlapping stretches of the real data."""
    count = real.size // stretch_length
    if count < 2:
        return UNAVAILABLE
    values = []
    for i in range(count):
        result = _safely(stat, real[i * stretch_length:(i + 1) * stretch_length])
        if result is not None and np.isfinite(_value(result)):
            values.append(_value(result))
    if len(values) < 2:
        return UNAVAILABLE
    return {"min": float(np.min(values)), "median": float(np.median(values)),
            "max": float(np.max(values)), "stretches": len(values)}


def check_realism(real, generated: Sequence, statistics: Sequence[RealismStat],
                  limits: Mapping[str, Sequence[float]], stretch_length: int,
                  guard: RunGuard | None) -> dict:
    """Compare generated series with user limits, and show the real data's own wobble.

    Decides on the median of each primary statistic across generated series. Secondary
    statistics are shown and never decide. Outside limits, or only secondary limits, stops
    the run unless a guard holds a human-approved override; the report says so.
    """
    if limits is None or not limits:
        raise CheckFailure("Q7", "Realism needs limits from the human or the spec.", limits,
                           "{statistic: [low, high]}")
    if stretch_length is None:
        raise CheckFailure("Q7", "Realism needs a stated stretch length.", None, "a whole number")
    real_array = np.asarray(real, dtype=float).ravel()
    series = [np.asarray(s, dtype=float).ravel() for s in generated]
    if not series:
        raise CheckFailure("I1", "No generated series to check.", 0, "at least 1")
    names = {stat.name for stat in statistics}
    unknown = sorted(set(limits) - names)
    unlimited = sorted(s.name for s in statistics if not s.secondary and s.name not in limits)
    if unknown or unlimited:
        raise CheckFailure("Q7", "Limits and primary statistics must match one to one.",
                           {"limits_without_statistic": unknown, "primary_without_limit": unlimited},
                           "a limit for every primary statistic")

    rows, outside = [], {}
    primary_limited = 0
    for stat in statistics:
        results = [_safely(stat, s) for s in series]
        values = [_value(r) for r in results if r is not None and np.isfinite(_value(r))]
        median = float(np.median(values)) if values else None
        limit = limits.get(stat.name)
        within = None
        if limit is not None:
            within = median is not None and limit[0] <= median <= limit[1]
            if not stat.secondary:
                primary_limited += 1
                if not within:
                    outside[stat.name] = {"generated_median": median, "limits": list(limit)}
        real_result = _safely(stat, real_array)
        rows.append({"statistic": stat.name, "secondary": stat.secondary,
                     "real": UNAVAILABLE if real_result is None else real_result,
                     "generated_median": UNAVAILABLE if median is None else median,
                     "generated_series_used": len(values), "limits": list(limit) if limit else None,
                     "within_limits": within, "real_stretches": stretch_wobble(stat, real_array, stretch_length)})
    report = {"statistics": rows, "stretch_length": stretch_length, "outside_limits": outside,
              "passed": False, "reading": "not disproved", "overridden_rules": []}
    breaches = []
    if primary_limited == 0:
        breaches.append(CheckFailure("I3", "Realism cannot pass on kurtosis or squared-return "
                                           "autocorrelation alone.", sorted(limits),
                                     "at least one primary statistic with limits"))
    if outside:
        breaches.append(CheckFailure("I1", "Generated data falls outside the stated limits.", outside,
                                     "generated median inside each limit"))
    for breach in breaches:
        if guard is None:
            raise breach
        guard.enforce(breach)
        report["overridden_rules"].append(breach.rule_id)
    report["passed"] = not breaches
    if breaches:
        report["reading"] = "failed realism; continued under a human-approved override"
    return report
