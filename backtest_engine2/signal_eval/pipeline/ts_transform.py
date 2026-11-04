"""Own-history transforms (D46): zscore, rank, scale, quantile. Window d in panel dates, trailing only, d >= 2, min_obs required."""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

_NORM = NormalDist()


def _check(d: int, min_obs: int):
    if d < 2:
        raise ValueError("d must be >= 2")
    if not 2 <= min_obs <= d:
        raise ValueError("min_obs must be between 2 and d")


def _warm(out: pd.DataFrame, d: int) -> pd.DataFrame:
    out.iloc[: d - 1] = np.nan
    return out


def ts_zscore(x: pd.DataFrame, *, d: int, min_obs: int) -> pd.DataFrame:
    _check(d, min_obs)
    mu, sd = x.rolling(d, min_periods=min_obs).mean(), x.rolling(d, min_periods=min_obs).std()
    return _warm((x - mu) / sd.replace(0.0, np.nan), d)


def ts_rank(x: pd.DataFrame, *, d: int, min_obs: int) -> pd.DataFrame:
    """Fraction of the window's valid values that are <= today's, in (0, 1]."""
    _check(d, min_obs)

    def f(w):
        v = w[~np.isnan(w)]
        return np.nan if np.isnan(w[-1]) or len(v) < min_obs else float((v <= w[-1]).sum()) / len(v)

    return _warm(x.rolling(d, min_periods=1).apply(f, raw=True), d)


def ts_scale(x: pd.DataFrame, *, d: int, min_obs: int) -> pd.DataFrame:
    _check(d, min_obs)
    lo, hi = x.rolling(d, min_periods=min_obs).min(), x.rolling(d, min_periods=min_obs).max()
    return _warm((x - lo) / (hi - lo).replace(0.0, np.nan), d)


def ts_quantile(x: pd.DataFrame, *, d: int, min_obs: int, driver: str, eps: float = 1e-6) -> pd.DataFrame:
    _check(d, min_obs)
    if driver not in ("gaussian", "uniform", "cauchy"):
        raise ValueError("driver must be gaussian, uniform or cauchy")
    r = ts_rank(x, d=d, min_obs=min_obs).clip(lower=eps, upper=1 - eps)
    f = {"gaussian": _NORM.inv_cdf, "uniform": lambda p: 2 * p - 1, "cauchy": lambda p: math.tan(math.pi * (p - 0.5))}[driver]
    return r.apply(lambda c: c.map(lambda v: f(v) if not np.isnan(v) else np.nan))
