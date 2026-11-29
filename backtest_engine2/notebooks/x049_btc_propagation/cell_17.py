# =================================================================================================
# x049 CELL 17 — ADA-ONLY: COSTS (Stage 3) + ENGINE RUN (Stage 4) + TRIPWIRE + DRAWDOWN
# =================================================================================================
import numpy as np
import pandas as pd
from backtest.costs import Commission, Spread, Swap, CompositeCostModel
from backtest.engine import Engine
import data_hygiene as dh

BARS_PER_YEAR_H = 24 * 365.25
costs_ada = CompositeCostModel([
    Commission(bps=3.25),
    Spread(half_bps={"ADAUSD": 15.11 / 2}),
    Swap(swap_long=-30.0, swap_short=-30.0, trading_days=BARS_PER_YEAR_H),
])

WARMUP_BARS = 1082
engine_ada = Engine(panel, strat_ada, costs=costs_ada, liquidity=None, initial_capital=1_000_000.0)
result_ada = engine_ada.run(start=panel.dates[WARMUP_BARS])

print(f"Bars: {len(result_ada.equity_curve):,}   Rebalances: {result_ada.metadata['n_rebalances']:,}")
print(f"Final equity: ${result_ada.equity_curve.iloc[-1]:,.0f}   "
      f"Total return: {(result_ada.equity_curve.iloc[-1]/result_ada.metadata['initial_capital']-1):+.2%}")
print(f"Gross PnL: ${result_ada.gross_pnl.sum():,.0f}   Net PnL: ${result_ada.pnl.sum():,.0f}   "
      f"Costs: ${result_ada.costs.sum():,.0f}")
print(f"Max position weight: {result_ada.weights.abs().max().max():.2%}   "
      f"Max gross: {result_ada.weights.abs().sum(axis=1).max():.2%}")

pos = result_ada.positions[ASSET_ADA]
is_on = pos.abs() > 1e-9
entries_mask = is_on & ~is_on.shift(1).fillna(False)
exits_mask = (~is_on) & is_on.shift(1).fillna(False)
entry_times = pos.index[entries_mask]
exit_times = pos.index[exits_mask]
n_pairs = min(len(entry_times), len(exit_times))
mid_entry = prices[ASSET_ADA].reindex(entry_times[:n_pairs]).values
mid_exit = prices[ASSET_ADA].reindex(exit_times[:n_pairs]).values
m_bp, t_stat, n_tw = dh.gross_tripwire(mid_entry, mid_exit, np.ones(n_pairs), label="ADA-only GROSS mid-to-mid")

eq = result_ada.equity_curve
dd = (eq - eq.cummax()) / eq.cummax()
max_dd = dd.min()
max_dd_date = dd.idxmin()
print(f"\nMax drawdown: {max_dd:.2%} at {max_dd_date}")
for lvl in [0.10, 0.20, 0.30, 0.50]:
    breach = dd <= -lvl
    print(f"  breached -{int(lvl*100)}%: {'YES, first ' + str(dd[breach].index[0]) if breach.any() else 'no'}")
pct_time_over_10 = (dd <= -0.10).mean()
print(f"  fraction of time below -10%: {pct_time_over_10:.1%}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(eq.index, eq.values, color=PAL[1], lw=1.1, label="net equity")
axes[0].plot(eq.index, result_ada.metadata["initial_capital"] + result_ada.gross_pnl.cumsum().values,
             color=PAL[3], lw=1.0, ls="--", label="gross equity")
axes[0].axhline(result_ada.metadata["initial_capital"], color=GRAY, lw=0.8)
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_title(f"x049 ADA-ONLY — {n_pairs} round trips, gross {m_bp:+.1f}bp/trade (t{t_stat:+.1f}), max DD {max_dd:.1%}")
axes[1].fill_between(dd.index, dd.values * 100, 0, color=PAL[7], alpha=0.6)
axes[1].axhline(-10, color=GRAY, ls="--")
axes[1].set_ylabel("drawdown %")
fig.tight_layout()
cellplot(fig, 17, "ada_only_full_result")
