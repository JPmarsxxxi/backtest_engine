"""Deflated score (D2, D32, D33). Reuses backtest.selection by import: expected_max_sr, effective_k, Sidak, Bonferroni.

Named "deflated score", never "DSR". The luck level is expected_max_sr(K, var) with var = the variance of one mean score (se squared,
from the overlap-adjusted error, i.e. from the effective sample).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest.selection import bonferroni_pvalue, effective_k, expected_max_sr, sidak_pvalue


def _k(K) -> int:
    return max(int(K), 1)


def luck_level(K: int, se: float) -> float:
    """Expected largest mean score among K unrelated trials, each with error `se`."""
    return expected_max_sr(_k(K), float(se) ** 2)


def deflated_score(mean: float, se: float, K: int) -> float:
    """Probability the true mean score exceeds the luck level of K trials. At K = 1 it equals prob_above(0)."""
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    return float(norm.cdf((mean - luck_level(K, se)) / se))


def p_value_one_sided(mean: float, se: float) -> float:
    return float(norm.sf(mean / se))


def k_effective(trial_series: pd.DataFrame, threshold: float) -> int:
    """D33: independent trials among the per-date score series (columns), merged by correlation above `threshold` (required)."""
    return int(effective_k(trial_series, threshold=threshold))


def sanity_corrections(p: float, K: int) -> dict:
    """Sidak and Bonferroni adjusted p-values of an overlap-adjusted p-value (sanity checks, not the verdict)."""
    return dict(sidak=float(sidak_pvalue(p, _k(K))), bonferroni=float(bonferroni_pvalue(p, _k(K))))


def _flip_means(X: np.ndarray, block: int, reps: int, seed: int) -> np.ndarray:
    """Means of X (dates x trials) after random sign flips of whole date-blocks; rows = reps."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    nb = int(np.ceil(n / block))
    out = np.empty((reps, X.shape[1]))
    for r in range(reps):
        s = np.repeat(rng.choice([-1.0, 1.0], nb), block)[:n]
        out[r] = (X * s[:, None]).mean(0)
    return out


def signflip_pvalue(series: np.ndarray, block: int, reps: int, seed: int) -> float:
    """One-sided p-value that the mean score is above 0, from sign-flipping whole blocks (keeps the series' autocorrelation inside a block)."""
    x = np.asarray(series, float)
    x = x[~np.isnan(x)]
    null = _flip_means(x[:, None], block, reps, seed)[:, 0]
    return float((1 + (null >= x.mean()).sum()) / (1 + reps))


def signflip_p_two_sided(series: np.ndarray, block: int, reps: int, seed: int) -> float:
    """Two-sided version of signflip_pvalue: share of block sign-flips whose |mean| reaches the observed |mean| (D57)."""
    x = np.asarray(series, float)
    x = x[~np.isnan(x)]
    null = _flip_means(x[:, None], block, reps, seed)[:, 0]
    return float((1 + (np.abs(null) >= abs(x.mean())).sum()) / (1 + reps))


def signflip_max_null(X: np.ndarray, block: int, reps: int, seed: int) -> np.ndarray:
    """Null distribution of the largest mean score across K trials (columns), keeping their cross-dependence."""
    return _flip_means(np.nan_to_num(X), block, reps, seed).max(1)
