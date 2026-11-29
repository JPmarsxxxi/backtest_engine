"""Glue: a Synthetic -> SignalPanel -> ScoreEngine card. Also the cache of synthetic panels keyed by generator config (D37 keeps PathTensorCache)."""
from __future__ import annotations

import json
import os
import tempfile

import pandas as pd

from ..engine import ScoreEngine
from ..guard import Guard
from ..panel import FieldSpec, SignalPanel
from ..signal import NamedFeature
from .makers import Synthetic


def splits_for(dates: pd.DatetimeIndex, directory: str | None = None) -> Guard:
    """A SPLITS file with one open slice covering the dates and a sealed TEST slice after them (the engine requires one)."""
    d = directory or tempfile.mkdtemp(prefix="signal_eval_sim_")
    p = os.path.join(d, "splits.json")
    lo, hi = dates[0], dates[-1] + pd.Timedelta(days=1)
    doc = {"slices": [dict(name="SIM", sealed=False, **{"from": str(lo.date()), "to_exclusive": str(hi.date())}),
                      dict(name="TEST", sealed=True, **{"from": str((hi + pd.Timedelta(days=30)).date()), "to_exclusive": str((hi + pd.Timedelta(days=400)).date())})]}
    open(p, "w").write(json.dumps(doc))
    return Guard(p)


def panel_from(syn: Synthetic, guard: Guard, *, horizon: int, offset: int, freq: str) -> SignalPanel:
    sig = {"signal": syn.signal}
    specs = {"signal": FieldSpec(lag=0)}
    if syn.baseline is not None:
        specs["baseline"] = FieldSpec(lag=0)
    return SignalPanel(signal=sig, answer=syn.answer, guard=guard, horizon=horizon, answer_start_offset=offset, freq=freq,
                       answer_kind="supplied", specs=specs, baseline=syn.baseline, group=syn.group)


def score(syn: Synthetic, guard: Guard, *, horizon: int, offset: int, freq: str, engine_kw: dict, sign: int = 1):
    p = panel_from(syn, guard, horizon=horizon, offset=offset, freq=freq)
    e = ScoreEngine(p, NamedFeature("signal", sign=sign, min_history=0), **engine_kw)
    return e.run(["SIM"])


class SynthCache:
    """Synthetic panels keyed by generator name + config; same config returns the same object."""

    def __init__(self):
        self._d: dict[str, Synthetic] = {}
        self.hits = 0

    def get(self, maker, **config) -> Synthetic:
        key = maker.__name__ + json.dumps(config, sort_keys=True, default=str)
        if key in self._d:
            self.hits += 1
        else:
            self._d[key] = maker(**config)
        return self._d[key]
