"""Signal shaping for turnover (D55): clamp across dates, hump, trade_when. Each variant is a trial in K; the effect is rank-autocorrelation gain vs score lost."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.alpha_pipeline.turnover_control import _hump, _trade_when

from .._rank import avg_rank, row_corr
from ..signal import truncation_test
from .clamp import clamp_time


def clamp(signal: pd.DataFrame, *, k: float, window: int):
    """Clamp across dates on the signal itself (flagged, never dropped). Same function as the data clamp, role 'feature'."""
    return clamp_time(signal, k=k, window=window, role="feature")


def hump(signal: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    """Sticky signal: a stock's value is held until the move reaches the threshold."""
    if not threshold > 0:
        raise ValueError("threshold must be > 0")
    return _hump(signal, threshold)


def trade_when(signal: pd.DataFrame, trigger: pd.DataFrame, exit_: pd.DataFrame, *, trigger_build, exit_build, inputs: dict, cuts) -> pd.DataFrame:
    """Update only where `trigger`; exit wins on the same date and leaves NaN (not scored). Both frames must be causal.

    trigger_build / exit_build rebuild the frames from `inputs`; they must pass the truncation test and reproduce the frames given.
    """
    truncation_test(trigger_build, inputs, cuts)
    truncation_test(exit_build, inputs, cuts)
    if not trigger_build(inputs).equals(trigger) or not exit_build(inputs).equals(exit_):
        raise ValueError("trigger/exit frames are not what their builders produce")
    return _trade_when(signal, trigger, exit_)


def held_share(shaped: pd.DataFrame) -> pd.Series:
    """Per date, the share of valid values identical to the previous date's (held, so stale, scores)."""
    same = shaped.eq(shaped.shift(1)) & shaped.notna()
    return same.sum(axis=1) / shaped.notna().sum(axis=1).replace(0, np.nan)


def turnover_effect(before: pd.DataFrame, after: pd.DataFrame, answer: pd.DataFrame) -> dict:
    """Rank autocorrelation (one date apart) and mean score, before and after shaping: gain in persistence against score lost."""
    out = {}
    for tag, f in (("before", before), ("after", after)):
        R = avg_rank(f.to_numpy(float))
        A = avg_rank(answer.to_numpy(float))
        M = ~np.isnan(R) & ~np.isnan(A)
        ic = row_corr(R, A, M)
        Mac = ~np.isnan(R[1:]) & ~np.isnan(R[:-1])
        out[tag] = dict(rank_autocorr=float(np.nanmean(row_corr(R[1:], R[:-1], Mac))), mean_score=float(np.nanmean(ic)))
    out["autocorr_gain"] = out["after"]["rank_autocorr"] - out["before"]["rank_autocorr"]
    out["score_lost"] = out["before"]["mean_score"] - out["after"]["mean_score"]
    return out
