"""Optional outlier clamp (D42). Never on the answer. Clipped values are flagged, never dropped."""
from __future__ import annotations

import pandas as pd


def _guard(role: str, k: float):
    if role == "answer":
        raise ValueError("clamp is never applied to the answer (D42)")
    if role != "feature":
        raise ValueError("role must be 'feature'")
    if not k > 0:
        raise ValueError("k must be > 0")


def clamp_time(frame: pd.DataFrame, *, k: float, window: int, role: str, trailing: bool = True):
    """Along time per stock: clip to mu +- k*sd over `window` dates. trailing=True builds the band from the dates before t,
    so an outlier cannot widen its own band. Returns (clamped, flagged); warm-up cells are left unclipped."""
    _guard(role, k)
    if window < 2:
        raise ValueError("window must be >= 2")
    mu = frame.rolling(window, min_periods=window).mean()
    sd = frame.rolling(window, min_periods=window).std()
    if trailing:
        mu, sd = mu.shift(1), sd.shift(1)
    lo, hi = mu - k * sd, mu + k * sd
    flagged = (frame < lo) | (frame > hi)
    return frame.clip(lower=lo, upper=hi), flagged


def clamp_cross(frame: pd.DataFrame, *, k: float, role: str):
    """Across stocks per date: clip to the date's mu +- k*sd (raw-value panels). Returns (clamped, flagged)."""
    _guard(role, k)
    mu, sd = frame.mean(axis=1), frame.std(axis=1)
    lo, hi = mu - k * sd, mu + k * sd
    flagged = frame.lt(lo, axis=0) | frame.gt(hi, axis=0)
    return frame.clip(lower=lo, upper=hi, axis=0), flagged
