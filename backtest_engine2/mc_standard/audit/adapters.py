"""Adapters between the old Monte Carlo code and the known-answer suite. Reads and runs old code; edits nothing.

Only this folder may import old code. Everything here uses made-up data, and every process that
imports it has the access guard installed.

A generator is tested as the null of a luck test: fit it to a made-up answer, redraw the answer m
times, and rank the real signal-times-answer score among the redrawn ones. Running the full Engine
per path costs about 0.25 s, or about 26 CPU hours per cell, so this works on the generator's
tensor. structure_checks.py shows the two agree (engine_agrees_with_tensor).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

from . import access_guard  # noqa: F401  (installs the guard)

_ENGINE2 = Path(__file__).resolve().parents[2]
for _path in (str(_ENGINE2.parent), str(_ENGINE2)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
import pandas as pd
from scipy import stats

from . import old_code  # noqa: F401  (backtest.simulation = the audit's read-only copy; the live package is gone)
from backtest.simulation import (AntitheticAdapter, BlockBootstrapGenerator, GarchGenerator, GaussianGenerator,
                                 HistoricalReplayGenerator, JumpOverlayAdapter, LambertWTailAdapter,
                                 MultivariateGenerator, PathGenerator, PermutationGenerator,
                                 SobolGaussianGenerator, SobolMultivariateGenerator)
from signal_eval import metrics as old_metrics
from signal_eval.selection import signflip_p_two_sided
from signal_eval.simulation import makers as old_makers
from signal_eval.simulation import selftests as old_selftests
from signal_eval.simulation.power import power_curve, quick_card, quick_series
from signal_eval.simulation.validator import ValidatorSpec, validate as old_validate

from ..errors import mc_pvalue
from ..known_answers.makers import PATH_SCALE, KnownData, make, per_date_edge
from ..rng import stream

SIMULATIONS = 199  # alpha(m+1) = 10 at 5%, so the test is exact by M2. Gate precision comes from repetitions.
NW_LAG = 12        # The horizon used in signal_eval's own test configuration.
RESAMPLES = 400


def _two_d(array: np.ndarray) -> np.ndarray:
    return array.reshape(-1, 1) if array.ndim == 1 else array


# ------------------------------------------------------------------- generators, each fitted the documented way
GENERATORS = {
    "GaussianGenerator": lambda r: GaussianGenerator.fit(r),
    "SobolGaussianGenerator": lambda r: SobolGaussianGenerator.fit(r),
    "PermutationGenerator": lambda r: PermutationGenerator(r),
    "HistoricalReplayGenerator": lambda r: HistoricalReplayGenerator(r),
    "BlockBootstrapGenerator": lambda r: BlockBootstrapGenerator.fit(r),
    "GarchGenerator": lambda r: GarchGenerator.fit(r),
    "MultivariateGenerator": lambda r: MultivariateGenerator.fit(r),
    "SobolMultivariateGenerator": lambda r: SobolMultivariateGenerator.fit(r),
    # auto_select.py's jump settings on its block bootstrap.
    "JumpOverlayAdapter": lambda r: JumpOverlayAdapter(BlockBootstrapGenerator.fit(r), jump_intensity=0.01, jump_sigma=0.03),
    "AntitheticAdapter": lambda r: AntitheticAdapter(GaussianGenerator.fit(r)),
    "LambertWTailAdapter": lambda r: LambertWTailAdapter.fit(r, GaussianGenerator.fit(r)),
}


@dataclass(frozen=True)
class GeneratorNull:
    generator: str

    def __call__(self, data: KnownData, rng: np.random.Generator) -> float:
        real = _two_d(data.answer) * PATH_SCALE
        signal = _two_d(data.signal)
        dates, assets = real.shape
        generator = GENERATORS[self.generator](real)
        # AntitheticAdapter needs an even count, so draw one extra and use the first m.
        paths = generator.sample(SIMULATIONS + 1, dates, assets, int(rng.integers(0, 2**31 - 1)))[:SIMULATIONS]
        if assets == 1:
            s, observed_answer, simulated = signal, real, paths
        else:
            s = signal - signal.mean(axis=1, keepdims=True)
            observed_answer = real - real.mean(axis=1, keepdims=True)
            simulated = paths - paths.mean(axis=2, keepdims=True)
        observed = float(np.mean(s * observed_answer))
        draws = np.mean(s[None, :, :] * simulated, axis=(1, 2))
        return mc_pvalue(int(np.sum(draws >= observed)), SIMULATIONS).value


@dataclass(frozen=True)
class BlockBootstrapInterval:
    """Stability use of the old block generator: resample per-date scores and take a 95% percentile range."""
    block_length: int | None  # None uses the generator's own .fit heuristic.

    def __call__(self, data: KnownData, rng: np.random.Generator) -> tuple[float, float, float]:
        per_date = per_date_edge(data.signal, data.answer).reshape(-1, 1)
        generator = (BlockBootstrapGenerator.fit(per_date) if self.block_length is None
                     else BlockBootstrapGenerator(per_date, self.block_length))
        means = generator.sample(RESAMPLES, per_date.shape[0], 1, int(rng.integers(0, 2**31 - 1))).mean(axis=(1, 2))
        low, high = np.quantile(means, [0.025, 0.975])
        return float(per_date.mean()), float(low), float(high)


# ------------------------------------------------------------------- signal_eval nulls and tests, on panels
def synthetic(data: KnownData) -> old_makers.Synthetic:
    index = pd.date_range("2010-01-01", periods=data.signal.shape[0], freq="W-FRI")
    columns = [f"s{i}" for i in range(data.signal.shape[1])]
    return old_makers.Synthetic("known", pd.DataFrame(data.signal, index, columns),
                                pd.DataFrame(data.answer, index, columns))


def _rank_score(syn: old_makers.Synthetic) -> float:
    return float(np.nanmean(quick_series(syn)))


def block_resampled_null(data: KnownData, rng: np.random.Generator) -> float:
    """Exactly as lib/score.py uses it: block = horizon, statistic = mean rank IC."""
    base = synthetic(data)
    real = _rank_score(base)
    seeds = rng.integers(0, 2**31 - 1, SIMULATIONS)
    draws = [_rank_score(old_makers.block_resampled(base, block=NW_LAG, horizon=NW_LAG, seed=int(s))) for s in seeds]
    return mc_pvalue(int(np.sum(np.array(draws) >= real)), SIMULATIONS).value


def shuffled_null(data: KnownData, rng: np.random.Generator) -> float:
    base = synthetic(data)
    real = _rank_score(base)
    seeds = rng.integers(0, 2**31 - 1, SIMULATIONS)
    draws = [_rank_score(old_makers.shuffled(base, seed=int(s))) for s in seeds]
    return mc_pvalue(int(np.sum(np.array(draws) >= real)), SIMULATIONS).value


def _card(data: KnownData) -> dict:
    return quick_card(synthetic(data), NW_LAG)


def nw_t_test(data: KnownData, rng: np.random.Generator) -> float:
    return float(stats.norm.sf(_card(data)["t"]))


def naive_t_test(data: KnownData, rng: np.random.Generator) -> float:
    series = quick_series(synthetic(data))
    return float(stats.norm.sf(np.nanmean(series) / (np.nanstd(series, ddof=1) / np.sqrt(np.sum(~np.isnan(series))))))


def fixed_b_test(data: KnownData, rng: np.random.Generator) -> float:
    card = _card(data)
    return old_metrics.fixed_b(card["t"], np.arange(data.signal.shape[0]), NW_LAG, 1, 11)["p_fixed_b"]


def signflip_test(data: KnownData, rng: np.random.Generator) -> float:
    series = quick_series(synthetic(data))
    return signflip_p_two_sided(series, NW_LAG, old_metrics.SIGNFLIP_DRAWS, int(rng.integers(0, 2**31 - 1)))


# ------------------------------------------------------------------- NW error on the families
def nw_interval_repetition(case: str, version: str, truth: float, se_mult: float, rng, k: int) -> float:
    card = _card(make(case, version, "panel", rng))
    return float(abs(card["mean"] - truth) <= se_mult * card["se"])


def rank_ic_truth_repetition(case: str, version: str, rng, k: int) -> float:
    return _rank_score(synthetic(make(case, version, "panel", rng)))


# ------------------------------------------------------------------- self-tests, as signal_eval's own tests configure them
RUN_SPEC = old_selftests.RunSpec(
    n_dates=150, n_stocks=300, horizon=12, answer_weights=tuple(old_makers.flat_weights(12)), offset=1, freq="W-FRI",
    start="2010-01-01", strengths=(0.02, 0.05, 0.10), se_mult=2.0,
    engine_kw=dict(nw_lag=12, step=1, seed=7, tripwire_z=4.0, ic_cap=0.2, neutralise_against=None, min_stocks=3,
                   min_baseline_share=0.5), seed=101)
_PASSING_TESTS = {"A1": "pure_noise", "A2": "planted", "A3": "leak", "A5": "baseline_duplicate", "A6": "group_only",
                  "A7": "ties"}


def selftest_repetition(name: str, rng, k: int) -> float:
    """One seed of one self-test. Each old self-test is a single seed by design, so this repeats it."""
    spec = replace(RUN_SPEC, seed=RUN_SPEC.seed + 1000 * (k + 1))
    return float(bool(getattr(old_selftests, _PASSING_TESTS[name])(spec)["passed"]))


def noise_coverage_repetition(rng, k: int) -> float:
    spec = replace(RUN_SPEC, seed=RUN_SPEC.seed + k)
    return float(old_selftests.noise_coverage(spec, 1)["share"])


OVERLAP_MEASURES = ("nw_two_sided_rate", "fixed_b_rate", "signflip_rate", "nw_rate", "naive_rate")


def overlap_repetition(rng, k: int) -> list[float]:
    spec = replace(RUN_SPEC, seed=RUN_SPEC.seed + k)
    detail = old_selftests.overlap(spec, 1)["detail"]
    return [float(detail[tag][m]) for tag in ("a_fresh_signal", "b_persistent_signal") for m in OVERLAP_MEASURES]


# ------------------------------------------------------------------- validators
class FamilyGenerator(PathGenerator):
    """A generator that is exactly the truth: it draws from a known-answer family."""

    def __init__(self, case: str):
        self.case = case

    def sample(self, n_paths: int, n_steps: int, n_assets: int, seed: int) -> np.ndarray:
        out = np.empty((n_paths, n_steps, n_assets))
        for p in range(n_paths):
            answer = make(self.case, "no_edge", "price_path", stream(seed, "family_generator", p)).answer
            out[p] = _two_d(answer)[:n_steps] * PATH_SCALE
        return out

    def config(self) -> dict:
        return {"kind": "known_family", "case": self.case}


def old_validator_repetition(case: str, rng, k: int) -> list[float]:
    """Default thresholds. [correct generator passes, Gaussian passes, then each default test's pass on the correct one]."""
    from backtest.simulation import DEFAULT_THRESHOLDS, GeneratorValidator
    real = _two_d(make(case, "no_edge", "price_path", rng).answer) * PATH_SCALE
    validator = GeneratorValidator(real, seed=int(rng.integers(0, 2**31 - 1)))
    right = validator.validate(FamilyGenerator(case))
    wrong = validator.validate(GaussianGenerator.fit(real))
    return [float(right.overall_passed), float(wrong.overall_passed)] + [float(right.passed[m]) for m in DEFAULT_THRESHOLDS]


_VALIDATOR_SPEC = ValidatorSpec(share_tol=0.01, overlap_tol=0.05, overlap_lags=4, stocks_tol=0.1, group_tol=0.05)
_MAKER = dict(n_dates=150, n_stocks=300, horizon=4, answer_weights=tuple(old_makers.flat_weights(4)), start="2010-01-01",
              freq="W-FRI", signal_persistence=0.0)


def score_validator_repetition(rng, k: int) -> list[float]:
    """[same maker is trusted, a maker with the wrong overlap is trusted]. Tolerances from the routine's smoke spec."""
    real = old_makers.pure_noise(**_MAKER, seed=2 * k + 1)
    same = old_makers.pure_noise(**_MAKER, seed=2 * k + 2)
    wrong_maker = dict(_MAKER, horizon=1, answer_weights=tuple(old_makers.flat_weights(1)))
    wrong = old_makers.pure_noise(**wrong_maker, seed=2 * k + 2)
    return [float(old_validate(same, real.answer, _VALIDATOR_SPEC)["trusted"]),
            float(old_validate(wrong, real.answer, _VALIDATOR_SPEC)["trusted"])]


# ------------------------------------------------------------------- old stop rules
class _PowerMake:
    def __init__(self, case: str):
        self.case = case

    def __call__(self, strength: float, seed: int) -> old_makers.Synthetic:
        return synthetic(make(self.case, "planted", "panel", stream(seed, "power_family", 0)))


def power_truth_repetition(case: str, rng, k: int) -> float:
    card = _card(make(case, "planted", "panel", rng))
    return float(old_metrics.prob_above(card["mean"], card["se"], 0.0) >= 0.95)


def power_curve_repetition(case: str, truth: float, rng, k: int) -> list[float]:
    """power_curve's adaptive stop, with the routine's smoke-spec settings. Does p +/- 1.96 error hold the true power?"""
    seed0 = int(rng.integers(0, 2**31 - 10_000))
    table = power_curve(_PowerMake(case), [1.0], bar=0.0, confidence=0.95, nw_lag=NW_LAG, target_se=0.02, batch=50,
                        max_reps=2000, power_level=0.8, seed0=seed0)["table"].iloc[0]
    half = 1.96 * float(table["error"])
    return [float(abs(float(table["detected"]) - truth) <= half), float(table["reps"])]


class StandInEngine:
    """Has only what run_until_converged reads from an engine, without Engine's 0.25 s per path: an equal-weight book."""

    def __init__(self, case: str):
        self.generators = {"family": FamilyGenerator(case)}
        self.initial_capital = 1_000_000.0
        self.dates = pd.date_range("2010-01-01", periods=500 if case in ("tidy", "fat_tails", "slow_signals") else 250, freq="B")
        self.assets = make(case, "no_edge", "price_path", stream(0, "shape", 0)).answer
        self.assets = 1 if self.assets.ndim == 1 else self.assets.shape[1]

    def run(self, n_paths: int, seed: int, n_jobs: int):
        from backtest.simulation import MonteCarloResult
        tensor = self.generators["family"].sample(n_paths, len(self.dates), self.assets, seed)
        book = tensor.mean(axis=2)
        columns = [f"path_{i}" for i in range(n_paths)]
        returns = pd.DataFrame(book.T, self.dates, columns)
        equity = self.initial_capital * (1 + returns).cumprod()
        return MonteCarloResult({"family": returns}, {"family": equity}, self.initial_capital, n_paths, seed, {})


def sharpe_truth_repetition(case: str, rng, k: int) -> float:
    return float(_sharpes(StandInEngine(case).run(1, int(rng.integers(0, 2**31 - 1)), 1))[0])


def run_until_converged_repetition(case: str, truth: float, rng, k: int) -> list[float]:
    """Old defaults: metric sharpe, target_se 0.05, batch 100, min_paths 200. Real old stop logic, stand-in book."""
    from backtest.simulation import run_until_converged
    out = run_until_converged(StandInEngine(case), seed=int(rng.integers(0, 2**31 - 1)), n_jobs=1)
    sharpes = _sharpes(out.result)
    se = sharpes.std(ddof=1) / np.sqrt(sharpes.size)
    return [float(abs(sharpes.mean() - truth) <= 1.96 * se), float(out.n_paths_used), float(out.converged)]


def _sharpes(result) -> np.ndarray:
    """Same value as compute_metrics(...).sharpe, without its 20 ms of other metrics (a test confirms they match)."""
    from backtest.metrics.core import sharpe_ratio
    frame = result.path_returns["family"]
    values = [sharpe_ratio(frame[c].dropna()) for c in frame.columns]
    return np.array([v for v in values if np.isfinite(v)])
