"""Signal contract (D14-D17, D22, D45). Import as `signal_eval.signal`; never put this folder itself on sys.path (stdlib `signal`)."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

from .panel import SignalPanel, SignalView


class SignalError(ValueError):
    pass


class LookaheadError(SignalError):
    pass


class Signal:
    """Scores stocks at date t from a SignalView. `sign` (+1 predicts a higher answer, -1 lower) and `min_history` have no defaults."""

    def __init__(self, *, sign: int, min_history: int):
        if sign not in (1, -1) or isinstance(sign, bool):
            raise SignalError("sign must be +1 or -1, declared before looking (D15)")
        if not isinstance(min_history, (int, np.integer)) or min_history < 0:
            raise SignalError("min_history must be an integer >= 0 grid steps (D22)")
        self.sign, self.min_history = int(sign), int(min_history)
        self.reasons: dict = {}

    def params(self) -> dict:
        return {}

    def required_data(self) -> list[str]:
        return []

    def spec(self) -> dict:
        c = type(self)
        return dict(cls=f"{c.__module__}.{c.__name__}", params=self.params(), sign=self.sign, min_history=self.min_history)

    def spec_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.spec(), sort_keys=True, default=str).encode()).hexdigest()

    def __repr__(self):
        return f"{type(self).__name__}({json.dumps(self.params(), sort_keys=True, default=str)}, sign={self.sign}, min_history={self.min_history})"

    def fit(self, view: SignalView) -> None:
        return None

    def generate_scores(self, view: SignalView, t) -> pd.Series | None:
        raise NotImplementedError

    def generate_scores_batch(self, panel: SignalPanel, dates) -> pd.DataFrame:
        """Scores for many dates, one date view each. NaN stays NaN (D14); a wrong index raises; None means all-NaN with a reason."""
        sha = self.spec_sha256()
        for n in self.required_data():
            if n not in panel.signal_names and n not in ("baseline", "group"):
                raise SignalError(f"required data {n!r} is not on the panel")
        rows = []
        for t in dates:
            v = panel.as_of(t, spec_sha256=sha)
            s = self.generate_scores(v, t)
            if s is None:
                self.reasons[pd.Timestamp(t)] = "signal returned nothing"
                rows.append(pd.Series(np.nan, index=panel.assets))
                continue
            if not isinstance(s, pd.Series) or not s.index.isin(panel.assets).all() or s.index.has_duplicates:
                raise SignalError(f"generate_scores at {pd.Timestamp(t).date()} returned an index that is not a subset of the panel's assets")
            rows.append(s.reindex(panel.assets).astype(float))
        return pd.DataFrame(np.vstack([r.to_numpy() for r in rows]), index=pd.DatetimeIndex(dates), columns=panel.assets)


class NamedFeature(Signal):
    def __init__(self, name: str, *, sign: int, min_history: int):
        super().__init__(sign=sign, min_history=min_history)
        self.name = name

    def params(self):
        return dict(name=self.name)

    def required_data(self):
        return [self.name]

    def generate_scores(self, view, t):
        return view.signal(self.name)

    def generate_scores_batch(self, panel, dates):
        if self.name not in panel.signal_names:
            raise SignalError(f"required data {self.name!r} is not on the panel")
        panel.guard.check("view", dates, spec_sha256=self.spec_sha256(), multi=True)
        ix = panel.date_index(dates)
        return pd.DataFrame(panel.signal_array(self.name)[ix], index=pd.DatetimeIndex(dates), columns=panel.assets)


class PrecomputedSignal(Signal):
    """A frozen spec's output (D17). The registry hashes by the sha of the spec that produced it."""

    def __init__(self, frame: pd.DataFrame, spec_sha256: str, *, sign: int, min_history: int):
        super().__init__(sign=sign, min_history=min_history)
        if not re.fullmatch(r"[0-9a-f]{64}", spec_sha256 or ""):
            raise SignalError("spec_sha256 must be the 64-hex sha256 of the frozen spec")
        self.frame, self._sha = frame, spec_sha256

    def params(self):
        return dict(source_spec=self._sha)

    def spec_sha256(self):
        return hashlib.sha256(json.dumps(dict(source=self._sha, sign=self.sign, min_history=self.min_history)).encode()).hexdigest()

    def generate_scores(self, view, t):
        return self.frame.loc[pd.Timestamp(t)]

    def generate_scores_batch(self, panel, dates):
        d = pd.DatetimeIndex(dates)
        if not self.frame.columns.equals(panel.assets):
            raise SignalError("precomputed frame columns differ from the panel's assets")
        if not d.isin(self.frame.index).all():
            raise SignalError("precomputed frame lacks some requested dates")
        panel.guard.check("view", d, spec_sha256=self.spec_sha256(), multi=True)
        return self.frame.loc[d].astype(float)


def truncation_test(build, inputs: dict, cuts, atol: float = 1e-9) -> None:
    """D45: a whole-table builder must give, up to each cut date, the same scores when the inputs are cut at that date.

    `build(inputs) -> DataFrame` (date x asset). Raises LookaheadError naming the first cut where rows up to the cut change.
    """
    full = build(inputs)
    for c in cuts:
        c = pd.Timestamp(c)
        part = build({k: v.loc[:c] for k, v in inputs.items()})
        a, b = full.loc[:c], part.loc[:c]
        if not a.index.equals(b.index) or not np.allclose(a.to_numpy(float), b.to_numpy(float), atol=atol, equal_nan=True):
            raise LookaheadError(f"scores up to {c.date()} change when data after {c.date()} is removed")
