# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# =================================================================================================
# x049 CELL 21 — STAGE 8: MONTE CARLO, BOTH strategies
#
# Quick-stress-test path (skills/10-simulation.md 15.1) -- gaussian (drift baseline) + permutation
# (MANDATORY lookahead-leak null) + block_bootstrap (practical default: preserves fat tails, vol
# clustering, autocorrelation, cross-asset correlation of the REAL 3-asset return matrix).
#
# real_returns = the PANEL's own asset return matrix (T x 3), NOT the strategy's portfolio returns --
# MonteCarloEngine reconstructs synthetic PRICE PANELS via panel_from_returns and re-runs the
# strategy on them, so the generator must model the underlying assets, not the strategy's P&L.
#
# n_paths=200 (not 1000+): compute budget given 2 strategies x 3 generators already multiplies out;
# 200 paths gives ~7% relative SE on path-level stats, adequate for a first stress read.

import numpy as np
import pandas as pd
from backtest.simulation import (
    MonteCarloEngine, BlockBootstrapGenerator, GaussianGenerator,
    PermutationGenerator, GeneratorValidator,
)

real_returns = prices.pct_change().fillna(0.0).to_numpy()  # (T, 3), T=len(panel.dates) exactly

gens = {
    "gaussian": GaussianGenerator.fit(real_returns),
    "block_bootstrap": BlockBootstrapGenerator.fit(real_returns),
    "permutation": PermutationGenerator(real_returns),
}

validator = GeneratorValidator(real_returns, n_paths=20, seed=0)
print("Generator validation (CI gate):")
for name, gen in gens.items():
    vr = validator.validate(gen)
    failed = [m for m, p in vr.passed.items() if not p]
    print(f"  {name:18s} overall_passed={vr.overall_passed}  failed={failed}")

WARMUP_BARS = 1082

mc_basket = MonteCarloEngine(
    strategy=BtcPropagationStrategy(hold_hours=48), generators=gens,
    assets=list(panel.assets_all), dates=panel.dates, costs=costs,
    initial_capital=1_000_000.0, warmup_bars=WARMUP_BARS,
).run(n_paths=200, seed=0, n_jobs=-1)

mc_ada = MonteCarloEngine(
    strategy=AdaPropagationStrategy(hold_hours=48), generators=gens,
    assets=list(panel.assets_all), dates=panel.dates, costs=costs_ada,
    initial_capital=1_000_000.0, warmup_bars=WARMUP_BARS,
).run(n_paths=200, seed=0, n_jobs=-1)

print("\nBASKET sensitivity table:")
sens_basket = mc_basket.sensitivity_table()
print(sens_basket.to_string())

print("\nADA-ONLY sensitivity table:")
sens_ada = mc_ada.sensitivity_table()
print(sens_ada.to_string())

# the critical check: is Sharpe on PERMUTATION centered near zero (no leak)?
agg_b = mc_basket.aggregate_metrics()
agg_a = mc_ada.aggregate_metrics()
print(f"\nLEAK CHECK -- Sharpe on permutation null:")
print(f"  basket:   mean={agg_b['permutation']['sharpe_mean']:.3f}  "
      f"(real single-path Sharpe was 0.55)")
print(f"  ADA-only: mean={agg_a['permutation']['sharpe_mean']:.3f}  "
      f"(real single-path Sharpe was 0.82)")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for i, (name, gen_res) in enumerate(mc_basket.metrics_per_path().items()):
    sharpes = [r.sharpe for r in gen_res if np.isfinite(r.sharpe)]
    axes[0].hist(sharpes, bins=30, alpha=0.5, label=name, color=PAL[i])
axes[0].axvline(0, color=GRAY, ls="--")
axes[0].axvline(0.55, color="black", ls="-", lw=1.5, label="real (single-path)")
axes[0].legend(fontsize=8)
axes[0].set_title("Basket — Sharpe distribution per generator (200 paths)")

for i, (name, gen_res) in enumerate(mc_ada.metrics_per_path().items()):
    sharpes = [r.sharpe for r in gen_res if np.isfinite(r.sharpe)]
    axes[1].hist(sharpes, bins=30, alpha=0.5, label=name, color=PAL[i])
axes[1].axvline(0, color=GRAY, ls="--")
axes[1].axvline(0.82, color="black", ls="-", lw=1.5, label="real (single-path)")
axes[1].legend(fontsize=8)
axes[1].set_title("ADA-only — Sharpe distribution per generator (200 paths)")
fig.tight_layout()
cellplot(fig, 21, "monte_carlo_compare")
