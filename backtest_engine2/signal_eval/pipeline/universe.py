"""Which stocks get scored each date (D40). A mask built from a declared column; applies to the answer too."""
from __future__ import annotations

import numpy as np
import pandas as pd


def top_n(field: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per date, the n largest of `field`; ties at the cutoff are kept; NaN is never in."""
    if n < 1:
        raise ValueError("n must be >= 1")
    v = field.to_numpy(float)
    cut = np.full(len(v), np.nan)
    for i, row in enumerate(v):
        r = row[~np.isnan(row)]
        if len(r):
            cut[i] = np.sort(r)[::-1][min(n, len(r)) - 1]
    return pd.DataFrame(~np.isnan(v) & (v >= cut[:, None]), field.index, field.columns)


def group_filter(group: pd.DataFrame, keep) -> pd.DataFrame:
    return group.isin(list(keep))


def apply_mask(mask: pd.DataFrame, *frames: pd.DataFrame):
    out = tuple(f.where(mask) for f in frames)
    return out[0] if len(out) == 1 else out


def breadth(mask: pd.DataFrame) -> pd.Series:
    """Effective breadth per date: how many stocks are scored."""
    return mask.sum(axis=1)


def check(mask: pd.DataFrame) -> None:
    if (mask.sum(axis=1) == 0).any():
        raise ValueError("universe leaves some dates empty")
