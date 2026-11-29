"""Small reference methods, so the suite can show it catches a broken tool (SPEC 5.5).

These exist only because the tests need them. A null test takes (data, rng) and returns a
p-value for "the signal has no edge". An interval method takes (data, rng) and returns
(estimate, lower, upper) at 95%.

Which is meant to work where:

- date_shuffle_test: correct on tidy data; a known flawed method on slow data (M3).
- date_ttest: fine when dates are independent; wrong on slow data.
- pooled_ttest: treats each cell as independent; wrong when one shock hits a whole date.
- time_shift_test: valid for independent stationary series, and conservative (M5).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from ..errors import mc_pvalue
from .makers import KnownData, edge_statistic, per_date_edge

SIMULATIONS = 999
TIME_SHIFT_RADIUS = 60
RESAMPLES = 400
COVERAGE_Z = float(stats.norm.ppf(0.975))


def _demeaned(array: np.ndarray) -> np.ndarray:
    return array if array.ndim == 1 else array - array.mean(axis=1, keepdims=True)


def _pairings(signal: np.ndarray, answer: np.ndarray) -> np.ndarray:
    """Matrix C with C[t, u] = signal at date t times answer at date u, averaged across assets."""
    s, a = _demeaned(signal), _demeaned(answer)
    if s.ndim == 1:
        return np.outer(s, a)
    return s @ a.T / s.shape[1]


def date_shuffle_test(data: KnownData, rng: np.random.Generator) -> float:
    """Shuffle whole dates of the answer against the signal, m = 999 times."""
    pairing = _pairings(data.signal, data.answer)
    dates = pairing.shape[0]
    observed = float(np.trace(pairing) / dates)
    order = rng.permuted(np.tile(np.arange(dates), (SIMULATIONS, 1)), axis=1)
    simulated = pairing[np.arange(dates), order].mean(axis=1)
    return mc_pvalue(int(np.sum(simulated >= observed)), SIMULATIONS).value


def date_ttest(data: KnownData, rng: np.random.Generator) -> float:
    """One-sided t-test on the per-date edge. Assumes dates are independent."""
    per_date = per_date_edge(data.signal, data.answer)
    t = per_date.mean() / (per_date.std(ddof=1) / math.sqrt(per_date.size))
    return float(stats.t.sf(t, per_date.size - 1))


def pooled_ttest(data: KnownData, rng: np.random.Generator) -> float:
    """One-sided t-test treating every date-asset cell as independent. Known to be wrong
    when a shock hits a whole date, so the cells are not independent."""
    cells = (_demeaned(data.signal) * _demeaned(data.answer)).ravel()
    t = cells.mean() / (cells.std(ddof=1) / math.sqrt(cells.size))
    return float(stats.t.sf(t, cells.size - 1))


def _shifted_statistic(signal: np.ndarray, answer: np.ndarray, shift: int) -> float:
    if shift > 0:
        return edge_statistic(signal[shift:], answer[:-shift])
    if shift < 0:
        return edge_statistic(signal[:shift], answer[-shift:])
    return edge_statistic(signal, answer)


def time_shift_test(data: KnownData, rng: np.random.Generator) -> float:
    """Yuan-Shou's truncated time-shift test (M5): u = B/(r+1), capped at 1.

    B counts shifts from -r to r, including zero, at least as strong as the real one.
    """
    observed = _shifted_statistic(data.signal, data.answer, 0)
    count = sum(_shifted_statistic(data.signal, data.answer, shift) >= observed
                for shift in range(-TIME_SHIFT_RADIUS, TIME_SHIFT_RADIUS + 1))
    return min(1.0, count / (TIME_SHIFT_RADIUS + 1))


def date_mean_interval(data: KnownData, rng: np.random.Generator) -> tuple[float, float, float]:
    """The average per-date edge, plus or minus 1.96 SEs. Assumes dates are independent."""
    per_date = per_date_edge(data.signal, data.answer)
    mean = float(per_date.mean())
    half = COVERAGE_Z * float(per_date.std(ddof=1)) / math.sqrt(per_date.size)
    return mean, mean - half, mean + half


def iid_bootstrap_interval(data: KnownData, rng: np.random.Generator) -> tuple[float, float, float]:
    """Percentile interval from resampling single dates. Ignores time dependence (G1)."""
    per_date = per_date_edge(data.signal, data.answer)
    draws = rng.integers(0, per_date.size, (RESAMPLES, per_date.size))
    means = per_date[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(per_date.mean()), float(low), float(high)


def stationary_bootstrap_means(per_date: np.ndarray, mean_length: int, resamples: int,
                               rng: np.random.Generator) -> np.ndarray:
    """Means of stationary-bootstrap resamples with geometric block lengths (G3)."""
    n = per_date.size
    starts = rng.integers(0, n, (resamples, n))
    continues = rng.random((resamples, n)) >= 1 / mean_length
    positions = starts.copy()
    for t in range(1, n):
        positions[:, t] = np.where(continues[:, t], (positions[:, t - 1] + 1) % n, starts[:, t])
    return per_date[positions].mean(axis=1)


def block_bootstrap_interval(mean_length: int):
    """A stationary-bootstrap percentile interval with a stated mean block length."""
    return _BlockInterval(mean_length)


class _BlockInterval:
    """A class, not a closure, so worker processes can load it."""

    def __init__(self, mean_length: int):
        self.mean_length = mean_length
        self.__name__ = f"block_bootstrap_interval_{mean_length}"

    def __call__(self, data: KnownData, rng: np.random.Generator) -> tuple[float, float, float]:
        per_date = per_date_edge(data.signal, data.answer)
        means = stationary_bootstrap_means(per_date, self.mean_length, RESAMPLES, rng)
        low, high = np.quantile(means, [0.025, 0.975])
        return float(per_date.mean()), float(low), float(high)


def running_se_stop(draw, *, pilot: int, target_se: float, max_runs: int) -> tuple[float, float, int]:
    """A deliberately naive stop rule: keep drawing until the running SE is under the target.

    Returns (mean, se, runs). This monitors a running SE from a small pilot, the design
    N1 warns about, so the gate has something real to evaluate.
    """
    values = [draw() for _ in range(pilot)]
    while True:
        array = np.asarray(values)
        se = float(array.std(ddof=1) / math.sqrt(array.size))
        if se <= target_se or array.size >= max_runs:
            return float(array.mean()), se, array.size
        values.append(draw())
