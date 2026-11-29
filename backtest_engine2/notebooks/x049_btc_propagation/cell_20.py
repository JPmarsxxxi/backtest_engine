# =================================================================================================
# x049 CELL 20 — STAGE 6: CPCV / MultiPathEngine, BOTH strategies
#
# Fresh strategy instances (existing ones carry mutated hold-timer state from the single-path runs).
# CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=48, embargo_pct=0.01):
#   purge_bars=48 = one full hold period, so no trade spans a train/test boundary uncleanly.
#   C(6,2)=15 splits, C(5,1)=5 paths.
#
# CAVEAT (flagging per skills/07 section 4.1): CPCV resets positions/cash at each contiguous segment
# boundary. Our strategy's self.in_position/bars_since_entry state does NOT know about that reset --
# a trade open at a segment boundary is truncated by the engine while the strategy object still
# thinks it's mid-hold into the next segment. This is a known limitation for path-dependent,
# event-triggered strategies under CPCV, not a bug -- flagged for the write-up.

import numpy as np
import pandas as pd
from backtest.splitters import CombinatorialPurgedCV
from backtest.engine import MultiPathEngine

splitter = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=48, embargo_pct=0.01)
n = len(panel.dates)
embargo_bars = int(n * splitter.embargo_pct)
print(f"Timeline: {n} bars   Splits: {splitter.n_splits()}   Paths: {splitter.n_paths()}   "
      f"Purge: {splitter.purge_bars}   Embargo: {embargo_bars}")

strat_basket_fresh = BtcPropagationStrategy(hold_hours=48)
strat_ada_fresh = AdaPropagationStrategy(hold_hours=48)

mp_basket = MultiPathEngine(panel, strat_basket_fresh, splitter, costs=costs, liquidity=None,
                             initial_capital=1_000_000.0).run(n_jobs=-1)
print(f"\nBASKET: splits={mp_basket.n_splits} paths={mp_basket.n_paths} "
      f"path_returns shape={mp_basket.path_returns.shape}")
print("Final equity per path:", mp_basket.path_equity.iloc[-1].round(0).to_dict())

mp_ada = MultiPathEngine(panel, strat_ada_fresh, splitter, costs=costs_ada, liquidity=None,
                          initial_capital=1_000_000.0).run(n_jobs=-1)
print(f"\nADA-ONLY: splits={mp_ada.n_splits} paths={mp_ada.n_paths} "
      f"path_returns shape={mp_ada.path_returns.shape}")
print("Final equity per path:", mp_ada.path_equity.iloc[-1].round(0).to_dict())

agg_basket = mp_basket.aggregate_metrics()
agg_ada = mp_ada.aggregate_metrics()

keys = ["sharpe", "calmar", "max_drawdown", "psr", "total_return"]
rows = {}
for k in keys:
    rows[k] = {"basket_mean": agg_basket[f"{k}_mean"], "basket_std": agg_basket[f"{k}_std"],
               "basket_min": agg_basket[f"{k}_min"], "basket_max": agg_basket[f"{k}_max"],
               "ada_mean": agg_ada[f"{k}_mean"], "ada_std": agg_ada[f"{k}_std"],
               "ada_min": agg_ada[f"{k}_min"], "ada_max": agg_ada[f"{k}_max"]}
cpcv_df = pd.DataFrame(rows).T
print("\nCPCV aggregate metrics (5 paths each):\n", cpcv_df.round(3).to_string())

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for c in mp_basket.path_equity.columns:
    axes[0].plot(mp_basket.path_equity.index, mp_basket.path_equity[c], color=PAL[0], alpha=0.5, lw=1.0)
axes[0].axhline(1_000_000, color=GRAY, lw=0.8)
axes[0].set_title("Basket — 5 CPCV paths")
for c in mp_ada.path_equity.columns:
    axes[1].plot(mp_ada.path_equity.index, mp_ada.path_equity[c], color=PAL[1], alpha=0.5, lw=1.0)
axes[1].axhline(1_000_000, color=GRAY, lw=0.8)
axes[1].set_title("ADA-only — 5 CPCV paths")
fig.tight_layout()
cellplot(fig, 20, "cpcv_paths")
