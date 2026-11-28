"""One-off numeric checks of specific old-code behaviour, all on made-up data.

    python -m mc_standard.audit.structure_checks <out.json> <workers>

Each check returns evidence. A surprise is reported, never patched.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapters as A  # noqa: F401  (guard and sys.path)
from . import old_code  # noqa: F401  (backtest.simulation = the audit's read-only copy)
from backtest.metrics import compute_metrics
from backtest.simulation import (AntitheticAdapter, BlockBootstrapGenerator, GaussianGenerator, HistoricalReplayGenerator,
                                 LambertWTailAdapter, MonteCarloEngine, MonteCarloResult, MultivariateGenerator,
                                 PathTensorCache, PermutationGenerator, ProbeBattery, SobolGaussianGenerator, fingerprint,
                                 select_generators)
from backtest.strategy.base import Strategy
from ..blocks import suggest_block_length
from ..known_answers.makers import PATH_SCALE, make
from ..rng import run_repetitions, stream


class FixedHalf(Strategy):
    rebalance_frequency = "daily"

    def generate_weights(self, data, t):
        return pd.Series(1.0 / data.prices.shape[1], index=data.prices.columns)

    def __repr__(self):
        return "FixedHalf()"


class SignalStrategy(Strategy):
    """Holds a known signal: long when positive, short when negative, in proportion to its size."""
    rebalance_frequency = "daily"

    def __init__(self, signal: pd.Series):
        self.signal = signal

    def generate_weights(self, data, t):
        return pd.Series({data.prices.columns[0]: float(self.signal.loc[t])})


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="B")


def engine_agrees_with_tensor() -> dict:
    """Does a tensor-level signal-times-return score rank paths as the full Engine's return does?"""
    rng = np.random.default_rng(1)
    dates = _dates(250)
    signal = pd.Series(np.clip(rng.standard_normal(250) * 0.3, -0.9, 0.9), dates)
    from backtest.risk.config import RiskConfig
    generator = GaussianGenerator(0.0, 0.01)
    tensor = generator.sample(60, 250, 1, 5)
    strategy = SignalStrategy(signal)
    engine_runs = MonteCarloEngine(strategy, {"g": generator}, ["a"], dates).run(n_paths=60, seed=5, n_jobs=1)
    engine_score = engine_runs.path_returns["g"].fillna(0).mean(axis=0).to_numpy()
    held = signal.shift(1).fillna(0).to_numpy()
    tensor_score = np.mean(held[None, :] * tensor[:, :, 0], axis=1)
    return {"paths": 60, "correlation": float(np.corrcoef(engine_score, tensor_score)[0, 1]),
            "note": "Weights set at t earn the return of t+1 in Engine, so the tensor score uses the signal lagged one row.",
            "risk_config_used": str(RiskConfig)[:40]}


def engine_reproducibility() -> dict:
    dates = _dates(60)
    generator = GaussianGenerator(0.0003, 0.01)
    runner = MonteCarloEngine(FixedHalf(), {"g": generator}, ["a", "b"], dates)
    first = runner.run(n_paths=6, seed=3, n_jobs=1).path_returns["g"]
    second = runner.run(n_paths=6, seed=3, n_jobs=1).path_returns["g"]
    parallel = runner.run(n_paths=6, seed=3, n_jobs=2).path_returns["g"]
    return {"same_seed_identical": bool(first.equals(second)), "one_and_two_jobs_identical": bool(first.equals(parallel)),
            "result_fields": list(MonteCarloResult.__dataclass_fields__),
            "note": "The result stores one seed and no per-path state, failures or plan."}


def nonfinite_paths_are_dropped_silently() -> dict:
    dates = _dates(60)
    rng = np.random.default_rng(2)
    good = rng.normal(0.001, 0.01, (60, 5))
    good[:, 0] = np.nan
    columns = [f"path_{i}" for i in range(5)]
    returns = pd.DataFrame(good, dates, columns)
    equity = 1_000_000 * (1 + returns.fillna(0)).cumprod()
    equity["path_0"] = np.nan
    result = MonteCarloResult({"g": returns}, {"g": equity}, 1_000_000.0, 5, 0, {})
    try:
        aggregate = result.aggregate_metrics()["g"]
        table = result.sensitivity_table()
        return {"paths": 5, "paths_with_no_data": 1, "raised": False, "sharpe_mean": aggregate["sharpe_mean"],
                "fields_reporting_a_failed_count": [k for k in aggregate if "fail" in k or "count" in k or "n_" in k],
                "table_columns": list(table.columns)[:4]}
    except Exception as exc:
        return {"raised": True, "error": f"{type(exc).__name__}: {exc}"[:200]}


def cache_key_collision() -> dict:
    """Two different histories with equal sums share real_checksum, so the path cache can serve wrong paths."""
    first = np.array([[0.25], [-0.5], [0.75], [0.5]])
    second = first[::-1].copy()
    with tempfile.TemporaryDirectory() as folder:
        cache = PathTensorCache(folder)
        a, b = BlockBootstrapGenerator(first, 2), BlockBootstrapGenerator(second, 2)
        tensor = a.sample(2, 4, 1, 1)
        cache.put(a, 1, 2, 4, 1, tensor)
        hit = cache.get(b, 1, 2, 4, 1)
        correct = b.sample(2, 4, 1, 1)
    return {"different_inputs": True, "same_config": a.config() == b.config(), "cache_hit": hit is not None,
            "served_wrong_paths": bool(hit is not None and not np.array_equal(hit, correct))}


def replay_is_degenerate_at_full_length() -> dict:
    real = np.random.default_rng(3).standard_normal((100, 1))
    paths = HistoricalReplayGenerator(real).sample(5, 100, 1, 1)
    return {"n_steps_equals_history": True, "all_paths_identical_to_real": bool(np.all(paths == real[None]))}


def sobol_and_multivariate_limits() -> dict:
    out = {}
    try:
        SobolGaussianGenerator(0.0, 0.01).sample(8, 250, 200, 1)
        out["sobol_250_steps_200_assets"] = "ran"
    except Exception as exc:
        out["sobol_250_steps_200_assets"] = f"{type(exc).__name__}: {exc}"[:150]
    try:
        MultivariateGenerator.fit(np.random.default_rng(0).standard_normal((100, 1)))
        out["multivariate_fit_one_asset"] = "ran"
    except Exception as exc:
        out["multivariate_fit_one_asset"] = f"{type(exc).__name__}: {exc}"[:150]
    return out


def antithetic_error_if_treated_as_independent() -> dict:
    """Mean of a symmetric metric on antithetic paths: pair-average SE against the plain SE old code would compute."""
    paths = AntitheticAdapter(GaussianGenerator(0.0, 1.0)).sample(20000, 1, 1, 1)[:, 0, 0]
    metric = paths**2
    plain = float(metric.std(ddof=1) / np.sqrt(metric.size))
    pairs = (metric[0::2] + metric[1::2]) / 2
    correct = float(pairs.std(ddof=1) / np.sqrt(pairs.size))
    linear = paths
    return {"even_metric_plain_se": plain, "even_metric_pair_se": correct, "understated_by": correct / plain,
            "odd_metric_plain_se": float(linear.std(ddof=1) / np.sqrt(linear.size)),
            "odd_metric_pair_se": float(((linear[0::2] + linear[1::2]) / 2).std(ddof=1) / np.sqrt(linear.size / 2))}


def lambert_w_forces_sample_moments() -> dict:
    base = GaussianGenerator(0.0, 0.01)
    plain = base.sample(4, 50, 1, 9)
    forced = LambertWTailAdapter(base, delta=0.1).sample(4, 50, 1, 9)
    return {"tensor_mean_equals_base_mean": bool(np.isclose(forced.mean(), plain.mean())),
            "tensor_std_equals_base_std": bool(np.isclose(forced.std(), plain.std())),
            "note": "Rescaled across the whole tensor, so paths depend on each other (B4, O6)."}


def _block_lengths() -> dict:
    """The old fit heuristic against the corrected estimator, on the same series."""
    rows = {}
    for case in ("tidy", "fat_tails", "slow_signals"):
        rng = stream(1, "block_compare", 0)
        old, new = [], []
        for _ in range(40):
            answer = make(case, "no_edge", "price_path", rng).answer
            old.append(BlockBootstrapGenerator.fit(answer.reshape(-1, 1)).block_length)
            new.append(suggest_block_length(answer)["stationary"])
        rows[case] = {"old_fit_median": float(np.median(old)), "corrected_median": float(np.median(new))}
    return rows


def _fingerprint_repetition(rng, k: int) -> list[float]:
    """A strategy unrelated to any market property, on one battery seed. Every score above 0.5 routes a generator."""
    scores = fingerprint(FixedHalf(), battery=ProbeBattery(seed=int(rng.integers(0, 2**31 - 1))), warmup_bars=60)
    keys = ("momentum", "mean_reversion", "vol_clustering", "jump_diffusion", "cross_section")
    return [scores[k] for k in keys]


def fingerprint_noise(workers: int, runs: int = 300) -> dict:
    run = run_repetitions(_fingerprint_repetition, master_seed=20261109, namespace="fingerprint", count=runs,
                          workers=workers, max_failed_share=1.0, guard=None)
    routed = run.values > 0.5
    keys = ("momentum", "mean_reversion", "vol_clustering", "jump_diffusion", "cross_section")
    return {"runs": run.completed, "failed": run.failed, "threshold": 0.5,
            "share_above_threshold": {k: float(routed[:, i].mean()) for i, k in enumerate(keys)},
            "sd_of_score_across_seeds": {k: float(run.values[:, i].std(ddof=1)) for i, k in enumerate(keys)},
            "any_axis_routes": float(routed.any(axis=1).mean()),
            "select_generators_default_threshold": select_generators.__defaults__[0]}


def permutation_preserves_assets() -> dict:
    real = np.random.default_rng(4).standard_normal((50, 3))
    path = PermutationGenerator(real).sample(1, 50, 3, 1)[0]
    return {"cross_section_kept_by_row": bool({tuple(r) for r in path} == {tuple(r) for r in real})}


def main(argv: list[str]) -> int:
    workers = int(argv[1])
    checks = {f.__name__: f() for f in (engine_agrees_with_tensor, engine_reproducibility,
                                        nonfinite_paths_are_dropped_silently, cache_key_collision,
                                        replay_is_degenerate_at_full_length, sobol_and_multivariate_limits,
                                        antithetic_error_if_treated_as_independent, lambert_w_forces_sample_moments,
                                        permutation_preserves_assets, _block_lengths)}
    checks["fingerprint_noise"] = fingerprint_noise(workers)
    Path(argv[0]).write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    print(json.dumps(checks, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
