"""Price-free hygiene helpers (D3, D12, D13). `data_hygiene.py` (the prices path) is untouched."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._rank import avg_rank, row_corr


class HygieneError(RuntimeError):
    pass


def constant_dates(frame: pd.DataFrame) -> pd.Series:
    """True on a date where the present values do not vary across stocks (IC undefined; a filler era shows up like this)."""
    v = frame.to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        mx = np.nanmax(np.where(np.isnan(v), -np.inf, v), axis=1)
        mn = np.nanmin(np.where(np.isnan(v), np.inf, v), axis=1)
    n = (~np.isnan(v)).sum(1)
    return pd.Series((n > 0) & (mx == mn), index=frame.index)


def modal_share(frame: pd.DataFrame) -> pd.Series:
    """Per date, the share of present values equal to the most common value."""
    v = frame.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    for i, row in enumerate(v):
        r = row[~np.isnan(row)]
        if len(r):
            out[i] = np.unique(r, return_counts=True)[1].max() / len(r)
    return pd.Series(out, index=frame.index)


def value_set(frame: pd.DataFrame, limit: int = 50):
    u = np.unique(frame.to_numpy(dtype=float)[~np.isnan(frame.to_numpy(dtype=float))])
    return u.tolist() if len(u) <= limit else f"{len(u)} distinct values"


def duplicates(long: pd.DataFrame, keys: list[str]) -> dict:
    """Exact duplicate rows and same-key rows with different values (state the combine rule before using either)."""
    exact = int(long.duplicated().sum())
    same_key = int(long.duplicated(keys, keep=False).sum())
    conflicting = int(long.drop_duplicates().duplicated(keys, keep=False).sum())
    return dict(exact=exact, same_key_rows=same_key, conflicting_rows=conflicting)


def gaps(frame: pd.DataFrame) -> dict:
    """Stocks that vanish and return: runs of missing dates sitting between present dates. Never filled."""
    ok = frame.notna().to_numpy()
    runs = 0
    stocks = 0
    for j in range(ok.shape[1]):
        col = ok[:, j]
        idx = np.flatnonzero(col)
        if len(idx) < 2:
            continue
        inner = col[idx[0]: idx[-1] + 1]
        r = int(((~inner[1:]) & inner[:-1]).sum())
        runs += r
        stocks += r > 0
    return dict(stocks_with_gaps=int(stocks), gap_runs=int(runs))


def coverage(signal: pd.DataFrame, answer: pd.DataFrame, flagged: pd.DataFrame | None = None) -> dict:
    """Census (D12). A cell is usable only if signal and answer are present, the signal is not constant on that date, and the cell is not flagged."""
    if not signal.index.equals(answer.index) or not signal.columns.equals(answer.columns):
        raise HygieneError("signal and answer must share index and columns")
    const = constant_dates(signal)
    present = signal.notna().to_numpy() & answer.notna().to_numpy()
    usable = present & ~const.to_numpy()[:, None]
    if flagged is not None:
        usable &= ~flagged.to_numpy(dtype=bool)
    per_date = usable.sum(1)
    modal = modal_share(signal)
    return dict(
        n_dates=len(signal), n_stocks=signal.shape[1],
        stocks_per_date=dict(min=int(per_date.min()), median=float(np.median(per_date)), max=int(per_date.max())),
        usable_cells=int(usable.sum()), present_cells=int(present.sum()),
        signal_nan_share=float(signal.isna().to_numpy().mean()),
        constant_signal_dates=int(const.sum()), constant_signal_share=float(const.mean()),
        modal_value_share=float(modal.mean()),
        answer_value_set=value_set(answer),
        duplicates_note="pass long-format data to duplicates() before pivoting",
        gaps=gaps(signal),
    )


def declare_split(name: str, lo, hi, census: dict | None) -> dict:
    """A split may not be declared without a census of the rows that are really usable in it."""
    if not census:
        raise HygieneError(f"split {name!r}: declare_split needs a coverage census")
    if census["usable_cells"] <= 0:
        raise HygieneError(f"split {name!r}: census shows no usable cells")
    return dict(name=name, lo=str(pd.Timestamp(lo)), hi=str(pd.Timestamp(hi)), usable_cells=census["usable_cells"],
                constant_signal_share=census["constant_signal_share"])


def shuffle_within_dates(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = values.copy()
    for i in range(out.shape[0]):
        idx = np.flatnonzero(~np.isnan(out[i]))
        out[i, idx] = out[i, rng.permutation(idx)]
    return out


def shuffle_tripwire(signal: pd.DataFrame, answer: pd.DataFrame, seed: int, z: float) -> dict:
    """D3: shuffle the signal within each date; the mean rank IC must be near 0. |mean| / SE > z means leakage or a bug."""
    rng = np.random.default_rng(seed)
    S = shuffle_within_dates(signal.to_numpy(dtype=float), rng)
    A = answer.to_numpy(dtype=float)
    M = ~np.isnan(S) & ~np.isnan(A)
    ic = row_corr(avg_rank(S), avg_rank(A), M)
    ic = ic[~np.isnan(ic)]
    if len(ic) < 2:
        return dict(mean=np.nan, se=np.nan, z=np.nan, n=len(ic), flagged=True, note="too few scoreable dates")
    se = ic.std(ddof=1) / np.sqrt(len(ic))
    zs = ic.mean() / se if se > 0 else np.inf
    return dict(mean=float(ic.mean()), se=float(se), z=float(zs), n=len(ic), flagged=bool(abs(zs) > z))

