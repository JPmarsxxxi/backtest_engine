# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# =================================================================================================
# x049 CELL 26 — PROPER GENERATIVE MONTE CARLO: co-generate BTC alongside the traded assets
#
# Fix for the real limitation found earlier: MonteCarloEngine's panel_from_returns() only builds
# `prices`, no features. Workaround: include BTC as a 4th column in the return tensor so the SAME
# generator draw produces a consistent synthetic BTC path alongside DOGE/ADA/XRP (preserving their
# real cross-correlation via block bootstrap), then compute dist/thresh_lo from the synthetic BTC
# column ourselves (same rolling 4h VWAP / 90d-quantile logic as cell_10) before building the panel
# and running the real Strategy/Engine. Parallelized with joblib from the start this time.
#
# TIMING TEST FIRST: n_paths=10 per generator to measure per-path cost before committing to more.

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from backtest.data import DataPanel, FieldSpec
from backtest.engine import Engine
from backtest.simulation import GaussianGenerator, BlockBootstrapGenerator, PermutationGenerator

FB_H = 4
THRESH_H = 90 * 24
ANN_FACTOR_H = 24 * 365.25
WARMUP_BARS = 1082

# 4-asset real return matrix: BTC first (the driving asset), then the 3 traded assets
asset_order = ["BTC"] + ASSETS  # ASSETS = ["DOGEUSD","ADAUSD","XRPUSD"] from cell_10
real_ret_4 = pd.concat([btc_close.pct_change(), prices.pct_change()], axis=1).fillna(0.0).to_numpy()
print(f"real_ret_4 shape: {real_ret_4.shape}  (expect ({len(panel.dates)}, 4))")

gens = {
    "gaussian": GaussianGenerator.fit(real_ret_4),
    "block_bootstrap": BlockBootstrapGenerator.fit(real_ret_4),
    "permutation": PermutationGenerator(real_ret_4),
}

DATES = panel.dates
N_STEPS = len(DATES)


def _build_panel_from_path(path_returns, dates, assets_traded, warmup_h, thresh_h):
    """path_returns: (n_steps, 4) = [BTC, asset0, asset1, asset2]. Returns a DataPanel."""
    btc_px = 100.0 * np.cumprod(1.0 + path_returns[:, 0])
    trad_px = 100.0 * np.cumprod(1.0 + path_returns[:, 1:], axis=0)

    btc_s = pd.Series(btc_px, index=dates)
    # synthetic VWAP-distance: no synthetic volume, use price-only rolling mean as the "VWAP" proxy
    # (block bootstrap doesn't preserve a separate volume series; this is the documented approximation)
    vwap = btc_s.rolling(FB_H).mean()
    dist = (btc_s - vwap) / btc_s
    thresh_lo = dist.rolling(thresh_h, min_periods=thresh_h // 2).quantile(0.01)

    prices_df = pd.DataFrame(trad_px, index=dates, columns=assets_traded)
    feat_dist = pd.concat({a: dist for a in assets_traded}, axis=1)
    feat_thresh = pd.concat({a: thresh_lo for a in assets_traded}, axis=1)

    return DataPanel(
        prices=prices_df,
        features={"dist": feat_dist, "thresh_lo": feat_thresh},
        specs={"prices": FieldSpec(lag=0), "dist": FieldSpec(lag=1), "thresh_lo": FieldSpec(lag=1)},
        check_outliers=False,
    )


def _run_one_mc_path(gen, seed, dates, assets_traded, strategy_cls, cost_model, warmup_h, thresh_h, ann_factor):
    tensor = gen.sample(n_paths=1, n_steps=len(dates), n_assets=4, seed=seed)[0]  # (n_steps, 4)
    synth_panel = _build_panel_from_path(tensor, dates, assets_traded, warmup_h, thresh_h)
    strat = strategy_cls(hold_hours=48)
    eng = Engine(synth_panel, strat, costs=cost_model, liquidity=None, initial_capital=1_000_000.0)
    res = eng.run(start=synth_panel.dates[warmup_h])
    r = res.returns.dropna().to_numpy()
    return r.mean() / r.std() * np.sqrt(ann_factor) if r.std() > 0 else 0.0


N_PATHS_TEST = 10
import time
for gen_name, gen in gens.items():
    t0 = time.time()
    sharpes = Parallel(n_jobs=-1)(
        delayed(_run_one_mc_path)(gen, 5000 + i, DATES, ASSETS, AdaPropagationStrategy, costs_ada,
                                   WARMUP_BARS, THRESH_H, ANN_FACTOR_H)
        for i in range(N_PATHS_TEST)
    )
    dt = time.time() - t0
    print(f"{gen_name:18s} n={N_PATHS_TEST}  wall={dt:.1f}s  ({dt/N_PATHS_TEST:.2f}s/path)  "
          f"Sharpe mean={np.mean(sharpes):+.3f} sd={np.std(sharpes):.3f}")
