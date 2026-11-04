"""Price-free comparisons between signals (D52): score, change and IC-series correlation, a by-chance level, correlation to the baseline.

Thresholds are declared by the caller (no defaults). Numbers are printed against them; this module never says REJECT, KEEP or BORDERLINE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._rank import avg_rank, row_corr
from .signal_hygiene import shuffle_within_dates

EMPTY_POOL = "uniqueness untested: no pool"


def _common(a: pd.DataFrame, b: pd.DataFrame):
    idx, cols = a.index.intersection(b.index), a.columns.intersection(b.columns)
    return a.loc[idx, cols], b.loc[idx, cols]


def score_corr(a: pd.DataFrame, b: pd.DataFrame, *, d: int) -> float:
    """Mean over the last d common dates of the per-date rank correlation of two signals' scores on their common stocks."""
    a, b = _common(a, b)
    a, b = a.iloc[-d:], b.iloc[-d:]
    Ra, Rb = avg_rank(a.to_numpy(float)), avg_rank(b.to_numpy(float))
    return float(np.nanmean(row_corr(Ra, Rb, ~np.isnan(Ra) & ~np.isnan(Rb))))


def change_corr(a: pd.DataFrame, b: pd.DataFrame, *, d: int) -> float:
    """Same, on date-to-date score changes."""
    a, b = _common(a, b)
    return score_corr(a.diff().iloc[1:], b.diff().iloc[1:], d=d)


def _pearson(x, y):
    return float("nan") if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0 else float(np.corrcoef(x, y)[0, 1])


def ic_series_corr(x: pd.Series, y: pd.Series, *, method: str, block: int | None = None) -> float:
    """pearson, temporal (recent dates weigh more, cosine), sign (agreement of signs), block_mean (pearson of block means)."""
    df = pd.concat([x, y], axis=1).dropna()
    a, b = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    if method == "pearson":
        return _pearson(a, b)
    if method == "sign":
        return _pearson(np.sign(a), np.sign(b))
    if method == "temporal":
        w = np.arange(len(a)) / len(a)
        den = np.sqrt((w * a * a).sum() * (w * b * b).sum())
        return float((w * a * b).sum() / den) if den > 0 else float("nan")
    if method == "block_mean":
        if not block or block < 1:
            raise ValueError("block_mean needs block >= 1")
        k = len(a) // block
        if k < 2:
            return float("nan")
        return _pearson(a[: k * block].reshape(k, block).mean(1), b[: k * block].reshape(k, block).mean(1))
    raise ValueError("method must be pearson, temporal, sign or block_mean")


def ic_corr_by_chance(answer: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, *, reps: int, seed: int, method: str = "pearson") -> dict:
    """Correlation of the two IC series when each signal is shuffled within date (unrelated signals facing the same answers)."""
    a, b = _common(a, b)
    ans = answer.loc[a.index, a.columns]
    A = avg_rank(ans.to_numpy(float))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        sa = avg_rank(shuffle_within_dates(a.to_numpy(float), rng))
        sb = avg_rank(shuffle_within_dates(b.to_numpy(float), rng))
        ia = row_corr(sa, A, ~np.isnan(sa) & ~np.isnan(A))
        ib = row_corr(sb, A, ~np.isnan(sb) & ~np.isnan(A))
        out.append(ic_series_corr(pd.Series(ia), pd.Series(ib), method=method))
    o = np.array(out)
    return dict(mean=float(np.nanmean(o)), lo=float(np.nanpercentile(o, 2.5)), hi=float(np.nanpercentile(o, 97.5)), reps=reps)


def compare(new_scores: pd.DataFrame, new_ic: pd.Series, pool: dict, *, answer: pd.DataFrame, d: int, block: int, thresholds: dict,
            null_reps: int, seed: int, baseline_scores: pd.DataFrame | None = None) -> dict:
    """Numbers against the declared thresholds. `pool` maps name -> dict(scores=DataFrame, ic=Series); `thresholds` needs keys
    score, change, ic_pearson (absolute values). Empty pool: the uniqueness line says untested."""
    need = {"score", "change", "ic_pearson"}
    if not need <= set(thresholds):
        raise ValueError(f"thresholds must declare {sorted(need)}")
    out = {"pool": {}, "baseline": None}
    if baseline_scores is not None:
        out["baseline"] = dict(score_corr=score_corr(new_scores, baseline_scores, d=d))
    if not pool:
        out["uniqueness"] = EMPTY_POOL
        return out
    for name, m in pool.items():
        row = dict(score=score_corr(new_scores, m["scores"], d=d), change=change_corr(new_scores, m["scores"], d=d))
        for meth in ("pearson", "temporal", "sign", "block_mean"):
            row["ic_" + meth] = ic_series_corr(new_ic, m["ic"], method=meth, block=block)
        row["ic_pearson_by_chance"] = ic_corr_by_chance(answer, new_scores, m["scores"], reps=null_reps, seed=seed)
        row["against_thresholds"] = {k: ("above" if abs(row[k if k != "ic_pearson" else "ic_pearson"]) > thresholds[k] else "at or below") + f" the declared {thresholds[k]}"
                                     for k in need}
        out["pool"][name] = row
    out["max_score_corr"] = max(abs(r["score"]) for r in out["pool"].values())
    return out
