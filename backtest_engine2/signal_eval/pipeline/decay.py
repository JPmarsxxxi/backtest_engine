"""Decay (D49): sma, linear, ema with a required window in panel dates, trailing only. Turnover control first, then decay."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .._rank import avg_rank, row_corr

METHODS = ("sma", "linear", "ema")


def decay(signal: pd.DataFrame, *, method: str, window: int, min_obs: int) -> pd.DataFrame:
    """Smooth along time per stock. A cell needs at least `min_obs` valid values in its trailing window, else NaN (no fill across gaps)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if window < 2 or not 1 <= min_obs <= window:
        raise ValueError("window must be >= 2 and 1 <= min_obs <= window")
    valid = signal.notna().rolling(window, min_periods=1).sum()
    if method == "sma":
        out = signal.rolling(window, min_periods=min_obs).mean()
    elif method == "linear":
        w = np.arange(1, window + 1, dtype=float)

        def f(x):
            m = ~np.isnan(x)
            return np.nan if m.sum() < min_obs else float((w[len(w) - len(x):][m] * x[m]).sum() / w[len(w) - len(x):][m].sum())

        out = signal.rolling(window, min_periods=1).apply(f, raw=True)
    else:
        out = signal.ewm(alpha=2.0 / (window + 1), adjust=False, ignore_na=True).mean()
    out = out.where(valid >= min_obs)
    out.iloc[: window - 1] = np.nan
    return out


def staleness_curve(panel, name: str, dates: pd.DatetimeIndex, max_lag: int) -> pd.Series:
    """Mean score of the signal as it was k dates ago against today's answer (k = 0..max_lag). Dates are checked by the guard."""
    panel.guard.check("score", dates, multi=True)
    ix = panel.date_index(dates)
    S = panel.signal_array(name)
    A = avg_rank(panel.answer_for_scoring())
    out = {}
    for k in range(max_lag + 1):
        ok = ix[ix - k >= 0]
        Rs = avg_rank(S[ok - k])
        Ra = A[ok]
        out[k] = float(np.nanmean(row_corr(Rs, Ra, ~np.isnan(Rs) & ~np.isnan(Ra))))
    return pd.Series(out, name="mean_score")
