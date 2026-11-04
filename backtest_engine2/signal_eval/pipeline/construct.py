"""Signal construction (D45): named feature, change over a lookback, composite, custom function."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .._rank import avg_rank
from ..signal import Signal


def feature_change(frame: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Change of a feature over `lookback` panel dates (rows). Trailing only."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    return frame - frame.shift(lookback)


class CompositeBuilder:
    """Sign-aligned average of named features, one frame at a time (a 300-feature composite never sits in memory whole).

    Each member contributes sign * (within-date average rank minus that date's mean rank); the sum is divided by n_members.
    """

    def __init__(self, n_members: int, index: pd.DatetimeIndex, columns: pd.Index):
        self.n, self.index, self.columns = n_members, index, columns
        self.acc = np.zeros((len(index), len(columns)))
        self.seen = 0

    def add(self, frame: pd.DataFrame, sign: int) -> None:
        if sign not in (1, -1):
            raise ValueError("member sign must be +1 or -1")
        if not frame.index.equals(self.index) or not frame.columns.equals(self.columns):
            raise ValueError("member frame does not match the composite's index and columns")
        R = avg_rank(frame.to_numpy(float))
        R = R - np.nanmean(R, axis=1, keepdims=True)
        self.acc += sign * np.nan_to_num(R)
        self.seen += 1

    def result(self) -> pd.DataFrame:
        if self.seen != self.n:
            raise ValueError(f"composite expected {self.n} members, got {self.seen}")
        return pd.DataFrame(self.acc / self.n, self.index, self.columns)


class CustomSignal(Signal):
    """A function of the date view. `fn(view) -> Series`. Whole-table versions must pass truncation_test."""

    def __init__(self, fn, name: str, *, sign: int, min_history: int, chosen_from: str | None = None):
        super().__init__(sign=sign, min_history=min_history)
        self.fn, self.name, self.chosen_from = fn, name, chosen_from

    def params(self):
        return dict(name=self.name, chosen_from=self.chosen_from)

    def generate_scores(self, view, t):
        return self.fn(view)
