# =================================================================================================
# x049 CELL 28 — IS "RANDOM TIMING" A VIABLE STRATEGY ON ITS OWN? Full metrics, not just Sharpe.
#
# cell_23's null only captured scalar Sharpe per replicate to save memory. Rerun a smaller sample
# (20 reps/strategy) capturing the FULL BacktestResult so we can report total return, drawdown,
# MinTRL etc -- the same bar the real strategy was held to.

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from backtest.engine import Engine
from backtest.metrics import compute_metrics

N_REPS_FULL = 20
ANN_FACTOR_H = 24 * 365.25

def _run_one_null_full(seed, asset_list, cost_model):
    entries = random_entry_bars(N_ENTRIES_REAL, N_BARS, HOLD, WARMUP_BARS, seed)
    rs = RandomTimingStrategy(entries, HOLD, asset_list)
    eng = Engine(panel, rs, costs=cost_model, liquidity=None, initial_capital=1_000_000.0)
    res = eng.run(start=panel.dates[WARMUP_BARS])
    rep = compute_metrics(res.returns, res.equity_curve, costs=res.costs, trades=res.trades, ann_factor=ANN_FACTOR_H)
    return rep, None

print("Running 20 full-metrics random-timing reps for BASKET and ADA-only...")
basket_reps = Parallel(n_jobs=4)(delayed(_run_one_null_full)(3000 + i, BASKET, costs) for i in range(N_REPS_FULL))
ada_reps = Parallel(n_jobs=4)(delayed(_run_one_null_full)(4000 + i, [ASSET_ADA], costs_ada) for i in range(N_REPS_FULL))

def summarize(reps, label, real_rep):
    sharpes = [r[0].sharpe for r in reps]
    total_rets = [r[0].total_return for r in reps]
    max_dds = [r[0].max_drawdown for r in reps]
    min_trls = [r[0].min_trl for r in reps]
    tuws = [r[0].time_under_water for r in reps]
    print(f"\n{label} random-timing, n={len(reps)} full reps:")
    print(f"  Sharpe:        mean={np.mean(sharpes):+.3f}  sd={np.std(sharpes):.3f}  "
          f"range=[{min(sharpes):+.3f}, {max(sharpes):+.3f}]   (real: {real_rep.sharpe:+.3f})")
    print(f"  Total return:  mean={np.mean(total_rets):+.1%}  range=[{min(total_rets):+.1%}, {max(total_rets):+.1%}]  "
          f"(real: {real_rep.total_return:+.1%})")
    print(f"  Max drawdown:  mean={np.mean(max_dds):.1%}  range=[{min(max_dds):.1%}, {max(max_dds):.1%}]  "
          f"(real: {real_rep.max_drawdown:.1%})")
    print(f"  MinTRL:        mean={np.mean(min_trls):,.0f}  (bars available: {len(panel.dates)-WARMUP_BARS:,})  "
          f"(real: {real_rep.min_trl:,.0f})")
    print(f"  Time-under-water: mean={np.mean(tuws):.1%}  (real: {real_rep.time_under_water:.1%})")

summarize(basket_reps, "BASKET", rep_basket)
summarize(ada_reps, "ADA-ONLY", rep_ada)

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].boxplot([[r[0].sharpe for r in basket_reps], [r[0].sharpe for r in ada_reps]], labels=["basket", "ada"])
axes[0].scatter([1, 2], [rep_basket.sharpe, rep_ada.sharpe], color="red", zorder=5, label="real")
axes[0].legend(fontsize=8); axes[0].set_title("Sharpe")
axes[1].boxplot([[r[0].max_drawdown for r in basket_reps], [r[0].max_drawdown for r in ada_reps]], labels=["basket", "ada"])
axes[1].scatter([1, 2], [rep_basket.max_drawdown, rep_ada.max_drawdown], color="red", zorder=5, label="real")
axes[1].legend(fontsize=8); axes[1].set_title("Max drawdown")
axes[2].boxplot([[r[0].total_return for r in basket_reps], [r[0].total_return for r in ada_reps]], labels=["basket", "ada"])
axes[2].scatter([1, 2], [rep_basket.total_return, rep_ada.total_return], color="red", zorder=5, label="real")
axes[2].legend(fontsize=8); axes[2].set_title("Total return")
fig.tight_layout()
cellplot(fig, 28, "random_timing_full_metrics")
