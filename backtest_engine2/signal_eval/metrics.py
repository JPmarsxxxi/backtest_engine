"""Report card (D29), probability above a bar (D30), detectable size and dates needed (D31), per-year table, rank autocorrelation.

Nothing price-side exists here: no return, Sharpe, drawdown, cost or turnover in money (Rule 1).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._rank import row_corr
from .selection import signflip_p_two_sided

FIXED_B_DRAWS = 20000
SIGNFLIP_DRAWS = 2000
BAR_ALPHA = 0.05  # D57

NO_PRICES_LINE = "no prices, no costs, no capacity: not evidence a strategy makes money"
ECONOMICS_LINE = "economics: UNTESTED: needs prices"
PERSISTENCE_NOTE = ("note (D58): for a slow, persistent signal the error is about 24 percent too small, so t reads about 1.3 times too big; "
                    "read the p-values as roughly double")


def pooled_nw(x, pos, lag: int, step: int) -> dict:
    """Mean, Newey-West (Bartlett) standard error and t of a per-date series, with the effective sample.

    Dates are cut into contiguous segments (grid gap larger than `step` starts a new one); autocovariances never cross a gap.
    n_eff = (naive variance of the mean) / (NW variance of the mean), capped to [1, n].
    """
    x = np.asarray(x, float)
    pos = np.asarray(pos)
    ok = ~np.isnan(x)
    x, pos = x[ok], pos[ok]
    n = len(x)
    if n < 10:
        return dict(mean=float(x.mean()) if n else np.nan, se=np.nan, t=np.nan, n=n, n_eff=np.nan)
    m = x.mean()
    e = x - m
    cut = np.flatnonzero(np.diff(pos) > step) + 1
    total = 0.0
    for seg in np.split(e, cut):
        k = len(seg)
        s = seg @ seg
        for j in range(1, min(lag, k - 1) + 1):
            s += 2 * (1 - j / (lag + 1)) * (seg[j:] @ seg[:-j])
        total += s
    var_mean = max(total, 1e-18) / n**2
    gamma0 = (e @ e) / n
    n_eff = float(np.clip(gamma0 / var_mean, 1.0, n))
    se = float(np.sqrt(var_mean))
    return dict(mean=float(m), se=se, t=float(m / se), n=n, n_eff=n_eff)


def _segments(pos, step: int) -> tuple:
    pos = np.asarray(pos)
    cut = np.flatnonzero(np.diff(pos) > step) + 1
    return tuple(len(g) for g in np.split(np.arange(len(pos)), cut))


@lru_cache(maxsize=64)
def _fixed_b_null(seg_lens: tuple, lag: int, draws: int, seed: int) -> np.ndarray:
    """|t| of the same estimator on iid normal series with the same segments: the finite-sample (fixed-b) null of |t| (D57)."""
    n = sum(seg_lens)
    x = np.random.default_rng(seed).standard_normal((draws, n))
    e = x - x.mean(1, keepdims=True)
    total = np.zeros(draws)
    a = 0
    for k in seg_lens:
        seg = e[:, a:a + k]
        a += k
        total += (seg * seg).sum(1)
        for j in range(1, min(lag, k - 1) + 1):
            total += 2 * (1 - j / (lag + 1)) * (seg[:, j:] * seg[:, :-j]).sum(1)
    t = x.mean(1) / (np.sqrt(np.maximum(total, 1e-18)) / n)
    return np.sort(np.abs(t))


def fixed_b(t: float, pos, lag: int, step: int, seed: int) -> dict:
    """Two-sided 5 percent bar for |t| and the p-value of the observed t, from the fixed-b null for these date positions."""
    if not np.isfinite(t):
        return dict(t_bar=np.nan, p_fixed_b=np.nan)
    pos = np.asarray(pos)
    null = _fixed_b_null(_segments(pos, step), lag, FIXED_B_DRAWS, seed)
    bar = float(null[int(np.ceil((1 - BAR_ALPHA) * len(null))) - 1])
    p = float((1 + (len(null) - np.searchsorted(null, abs(t), side="left"))) / (1 + len(null)))
    return dict(t_bar=bar, p_fixed_b=p)


def _extras(x, pos, lag: int, step: int, seed: int, stat: dict) -> dict:
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    p = np.nan
    if ok.sum() >= 10:
        p = signflip_p_two_sided(x[ok], block=lag, reps=SIGNFLIP_DRAWS, seed=seed)
    return dict(**fixed_b(stat["t"], np.asarray(pos)[ok], lag, step, seed), p_signflip=p)


def card(df: pd.DataFrame, lag: int, step: int, seed: int, clean: bool = False) -> dict:
    """D29 fixed fields for one block's per-date table (columns ic, extra, spread, rank_ac, pos, n_used, n_scored)."""
    sfx = "_clean" if clean else ""
    ic = df["ic" + sfx]
    s = pooled_nw(ic.to_numpy(), df["pos"].to_numpy(), lag, step)
    e = pooled_nw(df["extra" + sfx].to_numpy(), df["pos"].to_numpy(), lag, step)
    se_ = _extras(ic.to_numpy(), df["pos"].to_numpy(), lag, step, seed, s)
    ee_ = _extras(df["extra" + sfx].to_numpy(), df["pos"].to_numpy(), lag, step, seed + 1, e)
    ok = ic.dropna()
    return dict(
        mean_score=s["mean"], se=s["se"], t=s["t"], n_eff=s["n_eff"], n_dates=len(df), n_scored_dates=s["n"],
        hit_rate=float((ok > 0).mean()) if len(ok) else np.nan,
        t_bar=se_["t_bar"], p_fixed_b=se_["p_fixed_b"], p_signflip=se_["p_signflip"],
        extra_t_bar=ee_["t_bar"], extra_p_fixed_b=ee_["p_fixed_b"], extra_p_signflip=ee_["p_signflip"],
        extra_mean=e["mean"], extra_se=e["se"], extra_t=e["t"], extra_n_eff=e["n_eff"], extra_dates=e["n"],
        spread=float(df["spread"].mean()), rank_autocorr=float(df["rank_ac"].mean()),
        share_dates_scored=float(ic.notna().mean()), median_stocks_used=float(df["n_used"].median()),
    )


def prob_above(mean: float, se: float, bar: float) -> float:
    """D30: probability the true mean score is above a bar written before looking (normal on the overlap-adjusted error)."""
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    return float(norm.cdf((mean - bar) / se))


def min_detectable(se: float, alpha: float, power: float) -> float:
    """D31: smallest true mean the dates in hand detect at one-sided `alpha` with the stated `power`."""
    return float((norm.ppf(1 - alpha) + norm.ppf(power)) * se)


def dates_needed(se: float, n_dates: int, n_eff: float, bar: float, alpha: float, power: float) -> float:
    """D31: dates the bar would need, keeping the overlap ratio (dates per independent look) of the data in hand."""
    sigma2 = se**2 * n_eff
    n_ind = (norm.ppf(1 - alpha) + norm.ppf(power)) ** 2 * sigma2 / bar**2
    return float(n_ind * n_dates / n_eff)


def per_year(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(df.index.year)
    return pd.DataFrame({"mean_score": g["ic"].mean(), "extra": g["extra"].mean(), "dates": g["ic"].count()})


def rank_autocorr(ranks: np.ndarray, pos: np.ndarray, lag_steps: int, step: int) -> np.ndarray:
    """Per date: rank correlation of the score with the score `lag_steps * step` grid steps earlier, over common stocks.

    Only dates whose partner date was scored count; all else NaN. `ranks` rows are average ranks (NaN where not scored).
    """
    out = np.full(len(ranks), np.nan)
    where = {int(p): i for i, p in enumerate(pos)}
    for i, p in enumerate(pos):
        j = where.get(int(p) - lag_steps * step)
        if j is None:
            continue
        M = ~np.isnan(ranks[i]) & ~np.isnan(ranks[j])
        out[i] = row_corr(ranks[i][None], ranks[j][None], M[None])[0]
    return out
