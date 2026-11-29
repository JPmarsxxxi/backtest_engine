"""Neutralising (D47). `proportion` is required (1.0 = fully). Same-date information only. Rank first, then neutralise."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.alpha_pipeline.neutralisation import bucket  # noqa: F401  (per-date buckets of a field, reused as is)


def _prop(p: float):
    if not 0.0 < p <= 1.0:
        raise ValueError("proportion must be in (0, 1]")


def market(signal: pd.DataFrame, *, proportion: float) -> pd.DataFrame:
    _prop(proportion)
    return signal.sub(proportion * signal.mean(axis=1), axis=0)


def group(signal: pd.DataFrame, labels: pd.DataFrame, *, proportion: float) -> pd.DataFrame:
    """Subtract proportion x the within-group mean per date. A scored stock without a label raises."""
    _prop(proportion)
    if not signal.index.equals(labels.index) or not signal.columns.equals(labels.columns):
        raise ValueError("labels must share the signal's index and columns")
    if (signal.notna() & labels.isna()).any().any():
        raise ValueError("a scored stock has no group label; exclude it explicitly with the quality mask")
    out = signal.astype(float).copy()
    for i in range(len(signal)):
        row, lab = signal.iloc[i], labels.iloc[i]
        out.iloc[i] = row - proportion * row.groupby(lab).transform("mean")
    return out


def regress(signal: pd.DataFrame, against: dict[str, pd.DataFrame], *, proportion: float) -> pd.DataFrame:
    """Per date, remove proportion x the part of the signal explained by the declared columns (OLS with intercept; the level is kept)."""
    _prop(proportion)
    out = signal.astype(float).copy()
    cols = [against[k].to_numpy(float) for k in against]
    for i in range(len(signal)):
        y = signal.iloc[i].to_numpy(float)
        X = np.column_stack([np.ones(len(y))] + [c[i] for c in cols])
        m = ~np.isnan(y) & ~np.isnan(X).any(1)
        if m.sum() <= X.shape[1]:
            out.iloc[i] = np.nan
            continue
        beta = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
        explained = X[m][:, 1:] @ beta[1:]
        row = np.full(len(y), np.nan)
        row[m] = y[m] - proportion * explained
        out.iloc[i] = row
    return out


def check_group_sums(out: pd.DataFrame, labels: pd.DataFrame, tol: float) -> bool:
    worst = 0.0
    for i in range(len(out)):
        worst = max(worst, float(out.iloc[i].groupby(labels.iloc[i]).sum().abs().max()))
    return worst <= tol


def check_orthogonal(out: pd.DataFrame, against: dict[str, pd.DataFrame], tol: float) -> bool:
    return all(float(out.corrwith(f, axis=1).abs().max()) <= tol for f in against.values())
