"""Power runner with adaptive stopping (D35). Planted strengths and the stopping error are declared in advance by the caller."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import metrics as M
from .._rank import avg_rank, row_corr
from .makers import Synthetic


def quick_series(syn: Synthetic) -> np.ndarray:
    """Per-date rank IC of a Synthetic without the panel machinery (used inside Monte Carlo loops)."""
    S, A = avg_rank(syn.signal.to_numpy(float)), avg_rank(syn.answer.to_numpy(float))
    return row_corr(S, A, ~np.isnan(S) & ~np.isnan(A))


def quick_card(syn: Synthetic, nw_lag: int, step: int = 1) -> dict:
    return M.pooled_nw(quick_series(syn), np.arange(len(syn.signal)), nw_lag, step)


def power_curve(make, strengths, *, bar: float, confidence: float, nw_lag: int, target_se: float, batch: int, max_reps: int,
                power_level: float, seed0: int) -> dict:
    """Share of runs the D30 rule detects (prob_above(bar) >= confidence) at each planted strength.

    Each strength runs in batches until the binomial error on its share is below `target_se` (or `max_reps`).
    Returns the table and the smallest strength detected with at least `power_level` (NaN if none).
    """
    rows = []
    for s in strengths:
        hit, n = 0, 0
        while True:
            for k in range(batch):
                syn = make(s, seed0 + n)
                c = quick_card(syn, nw_lag)
                hit += int(M.prob_above(c["mean"], c["se"], bar) >= confidence)
                n += 1
            p = hit / n
            if np.sqrt(max(p * (1 - p), 1e-12) / n) <= target_se or n >= max_reps:
                break
        rows.append(dict(strength=s, detected=p, reps=n, error=float(np.sqrt(p * (1 - p) / n))))
    t = pd.DataFrame(rows)
    ok = t[t["detected"] >= power_level]
    return dict(table=t, min_detectable_strength=float(ok["strength"].min()) if len(ok) else float("nan"))
