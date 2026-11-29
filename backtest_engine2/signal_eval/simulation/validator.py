"""Generator validator gate (D36). Thresholds are required and come from the SPEC; a failing generator's output is marked untrusted."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import multivariate_normal, norm

from .._rank import avg_rank, row_corr
from .makers import BUCKET_SHARES, BUCKET_VALUES, Synthetic


@dataclass(frozen=True)
class ValidatorSpec:
    share_tol: float      # max absolute gap between a fake date's bucket share and the real mean share
    overlap_tol: float    # max absolute gap in answer rank correlation between dates k apart (k = 1..overlap_lags)
    overlap_lags: int
    stocks_tol: float     # max relative gap in median scored stocks per date
    group_tol: float      # max absolute gap in sorted group shares


def _bucket_shares(a: pd.DataFrame) -> np.ndarray:
    v = a.to_numpy()
    return np.stack([(np.isclose(v, b) & ~np.isnan(v)).sum(1) / np.maximum((~np.isnan(v)).sum(1), 1) for b in BUCKET_VALUES], axis=1)


def _overlap(a: pd.DataFrame, lags: int) -> np.ndarray:
    R = avg_rank(a.to_numpy())
    out = []
    for k in range(1, lags + 1):
        M = ~np.isnan(R[k:]) & ~np.isnan(R[:-k])
        out.append(np.nanmean(row_corr(R[k:], R[:-k], M)))
    return np.array(out)


def bucket_rank_corr(rho: float) -> float:
    """Exact rank correlation of two bucketed (5/20/50/20/5) answers whose hidden normals have correlation rho (ties at mid-ranks)."""
    p = BUCKET_SHARES
    cut = np.concatenate([[-np.inf], norm.ppf(np.cumsum(p)[:-1]), [np.inf]])
    mid = np.cumsum(p) - p / 2
    lo, hi = np.maximum(cut[:-1], -9.0), np.minimum(cut[1:], 9.0)
    cdf = lambda x, y: multivariate_normal.cdf([x, y], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    joint = np.array([[cdf(hi[i], hi[j]) - cdf(lo[i], hi[j]) - cdf(hi[i], lo[j]) + cdf(lo[i], lo[j]) for j in range(5)] for i in range(5)])
    var = (p * mid**2).sum() - 0.25
    return float((mid @ joint @ mid - 0.25) / var)


_GRID = np.linspace(-0.99, 0.99, 199)


@lru_cache(maxsize=1)
def _bucket_grid() -> np.ndarray:
    return np.array([bucket_rank_corr(r) for r in _GRID])


def fit_answer_weights(real_answer: pd.DataFrame, horizon: int) -> dict:
    """Window weights for the fake answer (D59) so its overlap at lags 1..horizon-1 matches the real answers' overlap.

    Real rank correlations are mapped back to hidden-normal correlations with `bucket_rank_corr` (exact), then the weights are the
    least-squares fit of their autocorrelation to those targets. The caller passes non-sealed dates only."""
    if horizon < 2:
        return dict(weights=np.ones(max(horizon, 1)), real=np.array([]), fitted=np.array([]))
    real = _overlap(real_answer, horizon - 1)
    grid, g = _GRID, _bucket_grid()
    target = np.interp(np.clip(real, g[0], g[-1]), g, grid)

    def acf(w):
        w = w / np.sqrt((w**2).sum())
        return np.array([(w[:-k] * w[k:]).sum() for k in range(1, horizon)])

    # many weight sets share one autocorrelation and the equal-weights start is a symmetric trap: fixed starts, keep the best
    starts = [np.ones(horizon), np.linspace(1.0, 0.1, horizon)] + list(np.random.default_rng(0).random((4, horizon)))
    fit = min((minimize(lambda w: ((acf(w) - target) ** 2).sum(), x0, method="L-BFGS-B") for x0 in starts), key=lambda f: f.fun)
    w = fit.x / np.sqrt((fit.x**2).sum())
    return dict(weights=w, real=real, fitted=np.array([bucket_rank_corr(r) for r in acf(w)]))


def validate(syn: Synthetic, real_answer: pd.DataFrame, spec: ValidatorSpec, real_group: pd.DataFrame | None = None) -> dict:
    checks = {}
    real_share = _bucket_shares(real_answer).mean(0)
    checks["bucket_shares"] = float(np.abs(_bucket_shares(syn.answer) - real_share).max())
    checks["overlap_pattern"] = float(np.abs(_overlap(syn.answer, spec.overlap_lags) - _overlap(real_answer, spec.overlap_lags)).max())
    mr, ms = np.median((~real_answer.isna()).sum(1)), np.median((~syn.answer.isna()).sum(1))
    checks["stocks_per_date"] = float(abs(ms - mr) / mr)
    if real_group is not None:
        if syn.group is None:
            checks["group_mix"] = float("inf")
        else:
            a = np.sort(real_group.iloc[0].value_counts(normalize=True).to_numpy())[::-1]
            b = np.sort(syn.group.iloc[0].value_counts(normalize=True).to_numpy())[::-1]
            n = max(len(a), len(b))
            checks["group_mix"] = float(np.abs(np.pad(a, (0, n - len(a))) - np.pad(b, (0, n - len(b)))).max())
    limits = dict(bucket_shares=spec.share_tol, overlap_pattern=spec.overlap_tol, stocks_per_date=spec.stocks_tol, group_mix=spec.group_tol)
    passed = {k: v <= limits[k] for k, v in checks.items()}
    ok = all(passed.values())
    syn.trusted = ok
    return dict(gaps=checks, limits={k: limits[k] for k in checks}, passed=passed, trusted=ok)
