"""Cross-sectional scaling per date (D48). Rank first, then neutralise. low_pct and high_pct are required."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest.alpha_pipeline import rank as _engine_rank


def winsor_scale(signal: pd.DataFrame, *, low_pct: float, high_pct: float) -> pd.DataFrame:
    """Winsorise at the percentiles and rescale to [-1, +1] (the engine's rank.run, with the percentiles made required)."""
    if not 0.0 <= low_pct < high_pct <= 1.0:
        raise ValueError("require 0 <= low_pct < high_pct <= 1")
    return _engine_rank.run(signal, low_pct=low_pct, high_pct=high_pct)


def ordinal(signal: pd.DataFrame) -> pd.DataFrame:
    """Average ranks scaled to [-1, +1]. One valid value gives 0; an all-tied date gives all 0 (the engine then reports it as not scored)."""
    r = signal.rank(axis=1, method="average")
    n = signal.notna().sum(axis=1)
    out = 2 * r.sub(1, axis=0).div((n - 1).replace(0, np.nan), axis=0) - 1
    return out.mask((n == 1).to_numpy()[:, None] & signal.notna(), 0.0)


def gauss_rank(signal: pd.DataFrame) -> pd.DataFrame:
    r = signal.rank(axis=1, method="average")
    n = signal.notna().sum(axis=1)
    return pd.DataFrame(norm.ppf(((r - 0.5).div(n, axis=0)).to_numpy()), signal.index, signal.columns)


def pinned_share(scaled: pd.DataFrame) -> pd.Series:
    """Per date, the share of valid values sitting at -1 or +1 (tail ties change the score)."""
    ok = scaled.notna().sum(axis=1)
    return ((scaled.abs() >= 1 - 1e-12).sum(axis=1)) / ok.replace(0, np.nan)
