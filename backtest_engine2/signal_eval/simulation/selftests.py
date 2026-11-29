"""Self-tests of the tool (D37, acceptance A). Each returns dict(name, passed, detail). All run arguments are in RunSpec (no defaults)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import metrics as M
from ..engine import ScoreEngine
from ..panel import FieldSpec, SignalPanel
from ..signal import LookaheadError, NamedFeature, truncation_test
from . import makers as mk
from .harness import panel_from, score, splits_for
from .power import quick_card, quick_series


@dataclass(frozen=True)
class RunSpec:
    n_dates: int
    n_stocks: int
    horizon: int
    answer_weights: tuple
    offset: int
    freq: str
    start: str
    strengths: tuple
    se_mult: float
    engine_kw: dict
    seed: int


def _guard(spec: RunSpec):
    idx = pd.date_range(spec.start, periods=spec.n_dates, freq=spec.freq)
    return splits_for(idx)


def _score(spec, syn, guard, **kw):
    return score(syn, guard, horizon=spec.horizon, offset=spec.offset, freq=spec.freq, engine_kw=dict(spec.engine_kw, **kw))


def _base(spec, **kw):
    return dict(n_dates=spec.n_dates, n_stocks=spec.n_stocks, seed=spec.seed, horizon=spec.horizon, answer_weights=spec.answer_weights,
                start=spec.start, freq=spec.freq, **kw)


def pure_noise(spec: RunSpec) -> dict:
    g = _guard(spec)
    syn = mk.pure_noise(**_base(spec, signal_persistence=0.0))
    c = _score(spec, syn, g).card("SIM")
    ok = abs(c["mean_score"]) <= spec.se_mult * c["se"]
    return dict(name="A1 pure noise", passed=bool(ok), detail=dict(mean=c["mean_score"], se=c["se"]))


def noise_coverage(spec: RunSpec, reps: int) -> dict:
    """Over many seeds the share of |mean| <= se_mult * se should sit near 95 percent."""
    hit = 0
    for r in range(reps):
        syn = mk.pure_noise(**dict(_base(spec, signal_persistence=0.0), seed=spec.seed + r))
        c = quick_card(syn, spec.engine_kw["nw_lag"])
        hit += abs(c["mean"]) <= spec.se_mult * c["se"]
    return dict(name="A1 coverage", share=hit / reps, reps=reps)


def planted(spec: RunSpec) -> dict:
    g = _guard(spec)
    rows = []
    for s in spec.strengths:
        syn = mk.planted(**_base(spec, strength=s, signal_persistence=0.0))
        c = _score(spec, syn, g).card("SIM")
        rows.append(dict(strength=s, planted_ic=syn.truth["ic"], mean=c["mean_score"], se=c["se"],
                         ok=abs(c["mean_score"] - syn.truth["ic"]) <= spec.se_mult * c["se"]))
    return dict(name="A2 planted", passed=all(r["ok"] for r in rows), detail=rows)


def leak(spec: RunSpec) -> dict:
    g = _guard(spec)
    base = mk.pure_noise(**_base(spec, signal_persistence=0.0))
    syn = mk.leak(base, noise_sd=0.5, seed=spec.seed + 1)
    syn.signal = syn.signal.iloc[:-1]
    syn.answer = syn.answer.iloc[:-1]
    r = _score(spec, syn, g)
    flagged = r.tripwire["SIM"]["flagged"]
    inputs = {"answer": base.answer}
    caught = False
    try:
        truncation_test(mk.leak_builder, inputs, [base.answer.index[spec.n_dates // 2]])
    except LookaheadError:
        caught = True
    return dict(name="A3 leak", passed=bool(flagged and caught), detail=dict(tripwire=flagged, truncation=caught, real_mean=r.tripwire["SIM"]["real_mean"]))


def overlap(spec: RunSpec, reps: int) -> dict:
    """Null rejection rate (one-sided, 5 percent) with overlapping answers, NW error vs the naive date-count error.

    Scenario a: signal fresh each date. Scenario b: signal persistent (AR(1), rho 0.9). Both against answers overlapping by `horizon`.
    """
    out = {}
    for tag, pers in (("a_fresh_signal", 0.0), ("b_persistent_signal", 0.9)):
        rej, naive, neff = 0, 0, []
        two, fb, sf = 0, 0, 0
        for r in range(reps):
            syn = mk.pure_noise(**dict(_base(spec, signal_persistence=pers), seed=spec.seed + r))
            ic = pd.Series(quick_series(syn))
            c = M.pooled_nw(ic.to_numpy(), np.arange(len(ic)), spec.engine_kw["nw_lag"], 1)
            rej += c["t"] > 1.645
            naive += ic.mean() / (ic.std(ddof=1) / math.sqrt(len(ic))) > 1.645
            neff.append(c["n_eff"])
            pos = np.arange(len(ic))
            two += abs(c["t"]) > 1.96
            fb += M.fixed_b(c["t"], pos, spec.engine_kw["nw_lag"], 1, spec.seed)["p_fixed_b"] < 0.05
            sf += M.signflip_p_two_sided(ic.to_numpy(), spec.engine_kw["nw_lag"], M.SIGNFLIP_DRAWS, spec.seed + r) < 0.05
        out[tag] = dict(nw_two_sided_rate=two / reps, fixed_b_rate=fb / reps, signflip_rate=sf / reps, nw_rate=rej / reps, naive_rate=naive / reps, mean_n_eff=float(np.mean(neff)), n=spec.n_dates)
    return dict(name="A4 overlap", detail=out)


def baseline_duplicate(spec: RunSpec) -> dict:
    g = _guard(spec)
    syn = mk.baseline_duplicate(**_base(spec, strength=0.1, copy_noise=0.3))
    c = _score(spec, syn, g).card("SIM")
    exact = mk.baseline_duplicate(**_base(spec, strength=0.1, copy_noise=0.3))
    exact.signal = exact.baseline.copy()
    r = _score(spec, exact, g)
    ok = abs(c["extra_mean"]) <= spec.se_mult * c["extra_se"] and c["mean_score"] > 0.02 and r.per_date["extra"].isna().all()
    return dict(name="A5 duplicate of baseline", passed=bool(ok),
                detail=dict(extra=c["extra_mean"], se=c["extra_se"], own=c["mean_score"], exact_copy_is_nan=bool(r.per_date["extra"].isna().all())))


def group_only(spec: RunSpec) -> dict:
    g = _guard(spec)
    syn = mk.group_factor(**dict(_base(spec, group_loading=0.8), n_groups=8))
    raw = _score(spec, syn, g).card("SIM")
    neu = _score(spec, syn, g, neutralise_against="group").card("SIM")
    ok = raw["mean_score"] > spec.se_mult * raw["se"] and abs(neu["mean_score"]) <= spec.se_mult * neu["se"]
    return dict(name="A6 country-only signal", passed=bool(ok), detail=dict(raw=raw["mean_score"], neutral=neu["mean_score"], neutral_se=neu["se"]))


def ties(spec: RunSpec) -> dict:
    g = _guard(spec)
    n = spec.n_dates
    idx = pd.date_range(spec.start, periods=n, freq=spec.freq)
    row = np.array([0.0, 0.25, 0.5, 0.5, 0.5, 1.0])
    cols = list("abcdef")
    A = pd.DataFrame(np.tile(row, (n, 1)), idx, cols)
    S = pd.DataFrame(np.tile(np.arange(1.0, 7.0), (n, 1)), idx, cols)
    syn = mk.Synthetic("ties", S, A)
    r = _score(spec, syn, g, min_stocks=3)
    hand = 15.5 / math.sqrt(17.5 * 15.5)
    got = r.per_date["ic"].iloc[0]
    ok = abs(got - hand) < 1e-12 and abs(hand - spearmanr(np.arange(1, 7), row).statistic) < 1e-12
    return dict(name="A7 tied answers", passed=bool(ok), detail=dict(got=got, hand=hand))


def run_all(spec: RunSpec, coverage_reps: int, overlap_reps: int) -> list[dict]:
    return [pure_noise(spec), noise_coverage(spec, coverage_reps), planted(spec), leak(spec), overlap(spec, overlap_reps),
            baseline_duplicate(spec), group_only(spec), ties(spec)]
