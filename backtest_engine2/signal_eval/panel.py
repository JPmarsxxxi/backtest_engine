"""SignalPanel and SignalView (D1, D5, D6, D7, D8, D40, D41): wide date x asset frames with point-in-time discipline.

Horizon, answer_start_offset and lag are counted in steps of the declared `freq` grid. The panel never holds a sealed date.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .guard import Guard
from .signal_hygiene import coverage


class PanelError(ValueError):
    pass


class MissingDateError(KeyError):
    pass


@dataclass(frozen=True)
class FieldSpec:
    lag: int
    missing: str = "drop"

    def __post_init__(self):
        if not isinstance(self.lag, (int, np.integer)) or self.lag < 0:
            raise PanelError("FieldSpec.lag must be a non-negative integer number of grid steps")
        if self.missing != "drop":
            raise PanelError("a signal is never filled across a gap: missing must be 'drop'")


def _check_frame(name: str, f: pd.DataFrame) -> None:
    if not isinstance(f, pd.DataFrame):
        raise PanelError(f"{name}: expected a DataFrame")
    if not isinstance(f.index, pd.DatetimeIndex):
        raise PanelError(f"{name}: index must be a DatetimeIndex")
    if not f.index.is_monotonic_increasing or f.index.has_duplicates:
        raise PanelError(f"{name}: index must be strictly increasing without duplicates")
    if f.columns.has_duplicates:
        raise PanelError(f"{name}: duplicate asset columns")


class SignalPanel:
    def __init__(self, signal, answer: pd.DataFrame, *, guard: Guard, horizon: int, answer_start_offset: int, freq: str,
                 answer_kind: str, specs: dict, baseline: pd.DataFrame | None = None, group: pd.DataFrame | None = None,
                 universe: pd.DataFrame | None = None, quality: pd.DataFrame | None = None, answer_values=None,
                 ack_offset_zero: bool = False, allow_snap: bool = False, data_sha: str | None = None):
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise PanelError("horizon must be an integer >= 1 grid steps")
        if not isinstance(answer_start_offset, (int, np.integer)) or answer_start_offset < 0:
            raise PanelError("answer_start_offset must be an integer >= 0 grid steps")
        if answer_start_offset == 0 and not ack_offset_zero:
            raise PanelError("answer_start_offset 0 (answer window starts on the feature date) needs ack_offset_zero=True")
        if answer_kind not in ("supplied", "derived_from_prices"):
            raise PanelError("answer_kind must be 'supplied' or 'derived_from_prices'")
        if not freq:
            raise PanelError("freq is required")
        self.guard, self.horizon, self.offset, self.freq = guard, int(horizon), int(answer_start_offset), freq
        self.answer_kind, self.allow_snap = answer_kind, allow_snap
        self._data_sha = data_sha

        _check_frame("answer", answer)
        self.dates, self.assets = answer.index, answer.columns
        self.grid = pd.date_range(self.dates[0], self.dates[-1], freq=freq)
        if not self.dates.isin(self.grid).all():
            bad = self.dates[~self.dates.isin(self.grid)]
            raise PanelError(f"{len(bad)} panel date(s) sit off the declared {freq} grid, first {bad[0].date()}")
        self._gpos = pd.Series(np.arange(len(self.grid)), index=self.grid)
        self.pos_of = self._gpos.reindex(self.dates).to_numpy()
        guard.check("load", self.dates, multi=True)

        if answer_values is not None:
            vals = np.unique(answer.to_numpy(dtype=float)[answer.notna().to_numpy()])
            if not np.isin(vals, np.asarray(answer_values, dtype=float)).all():
                raise PanelError(f"answer holds values outside the declared set {list(answer_values)}")
        self.universe = None
        if universe is not None:
            self._same("universe", universe)
            self.universe = universe.to_numpy(dtype=bool)
        self._answer = self._mask(answer.to_numpy(dtype=float))

        sig = {"signal": signal} if isinstance(signal, pd.DataFrame) else dict(signal)
        if not sig:
            raise PanelError("at least one signal is required")
        self._signal_src = sig
        self._cache: dict[str, np.ndarray] = {}
        need = list(sig) + (["baseline"] if baseline is not None else [])
        missing = [n for n in need if n not in specs]
        if missing:
            raise PanelError(f"specs must declare a FieldSpec (with lag) for: {missing}")
        self.specs = specs
        self._baseline_src = baseline
        self._baseline = None
        if baseline is not None:
            self._same("baseline", baseline)
        self._group_codes = None
        if group is not None:
            self._same("group", group)
            codes, uniq = pd.factorize(group.stack(future_stack=True), sort=True)
            arr = codes.reshape(group.shape)
            self._group_codes, self.group_labels = arr.astype(np.int64), uniq
        self.quality = None
        if quality is not None:
            self._same("quality", quality)
            self.quality = quality.to_numpy(dtype=bool)
        for n, spec in specs.items():
            if n in sig and callable(sig[n]) is False and sig[n] is not None:
                self._same(n, sig[n])

    def _same(self, name, f):
        _check_frame(name, f)
        if not f.index.equals(self.dates) or not f.columns.equals(self.assets):
            raise PanelError(f"{name}: index and columns must be identical to the answer's (no silent reindex)")

    def _mask(self, a):
        if self.universe is None:
            return a
        return np.where(self.universe, a, np.nan)

    def _shift(self, a: np.ndarray, lag: int) -> np.ndarray:
        if lag == 0:
            return a
        full = pd.DataFrame(a, index=self.dates).reindex(self.grid).shift(lag).reindex(self.dates)
        return full.to_numpy(dtype=float)

    @property
    def signal_names(self):
        return list(self._signal_src)

    def signal_array(self, name: str) -> np.ndarray:
        """Date x asset float array for one signal, loaded on first use (D5), lagged, universe-masked."""
        if name not in self._signal_src:
            raise PanelError(f"unknown signal {name!r}")
        if name not in self._cache:
            f = self._signal_src[name]
            f = f() if callable(f) else f
            self._same(name, f)
            self._cache[name] = self._mask(self._shift(f.to_numpy(dtype=float), self.specs[name].lag))
        return self._cache[name]

    def drop_cache(self, name: str | None = None) -> None:
        self._cache.pop(name, None) if name else self._cache.clear()

    def baseline_array(self):
        if self._baseline_src is None:
            return None
        if self._baseline is None:
            self._baseline = self._mask(self._shift(self._baseline_src.to_numpy(dtype=float), self.specs["baseline"].lag))
        return self._baseline

    def group_array(self):
        return self._group_codes

    def answer_for_scoring(self) -> np.ndarray:
        """For the score engine only: the answer on the same date as each score. Never reachable from a SignalView at a date."""
        return self._answer

    def cutoff(self, t) -> pd.Timestamp | None:
        """Last date whose answer is fully resolved at t: grid position of t minus horizon minus offset."""
        k = int(self._gpos[pd.Timestamp(t)]) - self.horizon - self.offset
        return self.grid[k] if k >= 0 else None

    def date_index(self, dates) -> np.ndarray:
        ix = self.dates.get_indexer(pd.DatetimeIndex(dates))
        if (ix < 0).any():
            raise MissingDateError(f"{int((ix < 0).sum())} date(s) not in the panel")
        return ix

    def as_of(self, t, spec_sha256: str | None = None, unlock=None, restrict: pd.DatetimeIndex | None = None) -> "SignalView":
        t = pd.Timestamp(t)
        self.guard.check("view", [t], spec_sha256=spec_sha256, unlock=unlock)
        if t not in self.dates:
            if not self.allow_snap:
                raise MissingDateError(f"{t.date()} is not a panel date (allow_snap is False)")
            t = self.dates[self.dates <= t][-1]
        return SignalView(self, t, restrict)

    def fit_view(self, train_dates, spec_sha256: str | None = None, unlock=None) -> "SignalView":
        """View at the last training date that sees only training dates and the answers resolved by then (D6)."""
        d = pd.DatetimeIndex(train_dates).sort_values()
        self.guard.check("fit", d, spec_sha256=spec_sha256, unlock=unlock, multi=True)
        return SignalView(self, d[-1], d)

    def data_sha(self) -> str:
        if self._data_sha:
            return self._data_sha
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self._answer).tobytes())
        h.update(str(self.dates.asi8.tobytes()).encode())
        h.update("|".join(map(str, self.assets)).encode())
        for n in self._signal_src:
            h.update(np.ascontiguousarray(self.signal_array(n)).tobytes())
        self._data_sha = h.hexdigest()
        return self._data_sha

    def checklist(self, name: str | None = None) -> dict:
        n = name or self.signal_names[0]
        sig = pd.DataFrame(self.signal_array(n), index=self.dates, columns=self.assets)
        ans = pd.DataFrame(self._answer, index=self.dates, columns=self.assets)
        flagged = None if self.quality is None else pd.DataFrame(self.quality, index=self.dates, columns=self.assets)
        c = coverage(sig, ans, flagged)
        c.update(date_range=(str(self.dates[0].date()), str(self.dates[-1].date())), horizon=self.horizon, answer_start_offset=self.offset,
                 freq=self.freq, sealed_declared=self.guard.sealed_names(), splits_sha256=self.guard.splits_sha256)
        return c


class SignalView:
    """What a signal may see at date t: its own history up to t, the baseline and group at t, and answers resolved by t."""

    def __init__(self, panel: SignalPanel, t: pd.Timestamp, restrict: pd.DatetimeIndex | None):
        self._p, self.t, self._restrict = panel, t, restrict
        self._i = int(panel.dates.get_loc(t))
        ok = np.ones(len(panel.dates), bool)
        ok[self._i + 1:] = False
        if restrict is not None:
            ok &= panel.dates.isin(restrict)
        self._ok = ok

    @property
    def assets(self) -> pd.Index:
        return self._p.assets

    def signal(self, name: str) -> pd.Series:
        return pd.Series(self._p.signal_array(name)[self._i], index=self._p.assets, name=name)

    def signal_history(self, name: str) -> pd.DataFrame:
        a = self._p.signal_array(name)
        return pd.DataFrame(a[self._ok], index=self._p.dates[self._ok], columns=self._p.assets)

    @property
    def baseline(self) -> pd.Series | None:
        b = self._p.baseline_array()
        return None if b is None else pd.Series(b[self._i], index=self._p.assets, name="baseline")

    @property
    def group(self) -> pd.Series | None:
        g = self._p.group_array()
        if g is None:
            return None
        lab = np.where(g[self._i] >= 0, np.asarray(self._p.group_labels, dtype=object)[np.maximum(g[self._i], 0)], None)
        return pd.Series(lab, index=self._p.assets, name="group")

    @property
    def quality(self) -> pd.Series | None:
        q = self._p.quality
        return None if q is None else pd.Series(q[self._i], index=self._p.assets, name="quality")

    def answer_resolved(self) -> pd.DataFrame:
        """Answers for dates <= t - horizon - answer_start_offset only (D6)."""
        cut = self._p.cutoff(self.t)
        if cut is None:
            return pd.DataFrame(np.empty((0, len(self._p.assets))), columns=self._p.assets, index=self._p.dates[:0])
        m = self._ok & (self._p.dates <= cut)
        return pd.DataFrame(self._p.answer_for_scoring()[m], index=self._p.dates[m], columns=self._p.assets)
