"""Splitters (D24-D28). Purge and embargo are in grid steps; purge is derived from the answer window, not chosen."""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panel import SignalPanel


class SplitError(ValueError):
    pass


def derived_purge(panel: SignalPanel) -> int:
    return panel.offset + panel.horizon


def _check_common(panel, purge, embargo, blocks):
    need = derived_purge(panel)
    if not isinstance(purge, (int, np.integer)) or purge < need:
        raise SplitError(f"purge {purge} is smaller than the derived minimum {need} (answer_start_offset + horizon): the answers would leak")
    if not isinstance(embargo, (int, np.integer)) or embargo < 0:
        raise SplitError("embargo must be an explicit number of grid steps >= 0")
    for b in blocks:
        if b not in panel.guard.by_name:
            raise SplitError(f"block {b!r} is not in the declared SPLITS")
        if panel.guard.by_name[b].sealed:
            raise SplitError(f"block {b!r} is sealed and cannot be used by a splitter")


@dataclass
class Fold:
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex
    label: str


class Splitter:
    kind = "base"

    def identity(self) -> dict:
        raise NotImplementedError

    def identity_sha(self) -> str:
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True, default=str).encode()).hexdigest()


class BlockSplit(Splitter):
    """Named blocks from SPLITS, no fit. Consecutive blocks must sit at least `purge` grid steps apart."""
    kind = "block"

    def __init__(self, panel: SignalPanel, blocks: list[str], *, purge: int, embargo: int):
        _check_common(panel, purge, embargo, blocks)
        self.panel, self.blocks, self.purge, self.embargo = panel, list(blocks), int(purge), int(embargo)
        self.dates = {b: panel.guard.dates_of(b, panel.dates) for b in blocks}
        for b, d in self.dates.items():
            if len(d) == 0:
                raise SplitError(f"block {b!r} has no panel dates")
        order = sorted(blocks, key=lambda b: self.dates[b][0])
        for a, b in zip(order, order[1:]):
            gap = panel._gpos[self.dates[b][0]] - panel._gpos[self.dates[a][-1]] - 1
            if gap < purge:
                raise SplitError(f"blocks {a} and {b} are {gap} grid steps apart; purge is {purge}: their answer windows overlap")

    def identity(self):
        return dict(kind=self.kind, blocks=self.blocks, purge=self.purge, embargo=self.embargo, splits=self.panel.guard.splits_sha256)


class WalkForward(Splitter):
    """Fit on dates up to the inclusive `train_end`, score each named test block after it. Fit mode only."""
    kind = "walk_forward"

    def __init__(self, panel: SignalPanel, *, train_end, test_blocks: list[str], purge: int, embargo: int, refit_every: int | None = None):
        _check_common(panel, purge, embargo, test_blocks)
        self.panel, self.test_blocks, self.purge, self.embargo = panel, list(test_blocks), int(purge), int(embargo)
        self.train_end, self.refit_every = pd.Timestamp(train_end), refit_every
        if refit_every is not None and refit_every < 1:
            raise SplitError("refit_every must be >= 1")
        if train_end is None:
            raise SplitError("train_end is required")
        self.train = panel.dates[panel.dates <= self.train_end]
        if len(self.train) == 0:
            raise SplitError("no panel dates up to train_end")
        self.folds = []
        for b in test_blocks:
            test = panel.guard.dates_of(b, panel.dates)
            if len(test) == 0:
                raise SplitError(f"test block {b!r} has no panel dates")
            gap = panel._gpos[test[0]] - panel._gpos[self.train[-1]] - 1
            if gap < purge:
                raise SplitError(f"train_end {self.train_end.date()} is {gap} steps before test block {b}; purge is {purge}")
            self.folds.append(Fold(self.train, test, b))

    def identity(self):
        return dict(kind=self.kind, train_end=str(self.train_end.date()), test_blocks=self.test_blocks, purge=self.purge,
                    embargo=self.embargo, refit_every=self.refit_every, splits=self.panel.guard.splits_sha256)


class CombinatorialPurgedCV(Splitter):
    """CPCV over the non-sealed dates of `pool_blocks`: n_groups contiguous groups, every choice of n_test_groups is a split."""
    kind = "cpcv"

    def __init__(self, panel: SignalPanel, *, pool_blocks: list[str], n_groups: int, n_test_groups: int, purge: int, embargo: int):
        _check_common(panel, purge, embargo, pool_blocks)
        if not (1 <= n_test_groups < n_groups):
            raise SplitError("need 1 <= n_test_groups < n_groups")
        self.panel, self.pool_blocks = panel, list(pool_blocks)
        self.n_groups, self.n_test_groups, self.purge, self.embargo = n_groups, n_test_groups, int(purge), int(embargo)
        pool = pd.DatetimeIndex(sorted(set().union(*[set(panel.guard.dates_of(b, panel.dates)) for b in pool_blocks])))
        if len(pool) < n_groups * 2:
            raise SplitError("pool too short for the requested groups")
        self.groups = [pool[i] for i in np.array_split(np.arange(len(pool)), n_groups)]
        self.combos = list(itertools.combinations(range(n_groups), n_test_groups))
        self.folds = []
        gp = panel._gpos
        for c in self.combos:
            test = pd.DatetimeIndex(np.sort(np.concatenate([self.groups[g].values for g in c])))
            drop = np.zeros(len(pool), bool)
            ppos = gp[pool].to_numpy()
            for g in c:
                lo, hi = gp[self.groups[g][0]], gp[self.groups[g][-1]]
                drop |= (ppos >= lo - purge) & (ppos <= hi + purge + embargo)
            self.folds.append(Fold(pool[~drop], test, "+".join(map(str, c))))
        self.n_splits = len(self.combos)
        self.n_paths = self.n_splits * n_test_groups // n_groups

    def paths(self) -> list[dict[int, int]]:
        """paths[j][group] = index of the split supplying that group's test scores on path j."""
        slots = {g: [i for i, c in enumerate(self.combos) if g in c] for g in range(self.n_groups)}
        return [{g: slots[g][j] for g in range(self.n_groups)} for j in range(self.n_paths)]

    def identity(self):
        return dict(kind=self.kind, pool_blocks=self.pool_blocks, n_groups=self.n_groups, n_test_groups=self.n_test_groups,
                    purge=self.purge, embargo=self.embargo, splits=self.panel.guard.splits_sha256)
