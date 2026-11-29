# =================================================================================================
# x049 CELL 13 — ENGINE STAGE 4: SINGLE-PATH RUN
#
# WARMUP: skip first 1,082 bars (Cell 10's measured thresh_lo NaN count).
# Mandatory gross mid-to-mid tripwire (PROTOCOL section 6), using engine's own realized entries.

import numpy as np
import pandas as pd
from backtest.engine import Engine
import data_hygiene as dh

WARMUP_BARS = 1082

engine = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=1_000_000.0)
result = engine.run(start=panel.dates[WARMUP_BARS])

print(f"Bars:          {len(result.equity_curve):,}  (panel has {len(panel.dates):,}, warmup skipped {WARMUP_BARS:,})")
print(f"Rebalances:    {result.metadata['n_rebalances']:,}")
print(f"Date range:    {result.metadata['start']} -> {result.metadata['end']}")
print(f"Final equity:  ${result.equity_curve.iloc[-1]:>14,.0f}")
print(f"Total return:  {(result.equity_curve.iloc[-1] / result.metadata['initial_capital'] - 1):+.2%}")
print(f"Total PnL (net): ${result.pnl.sum():>14,.0f}")
print(f"Total PnL (gross): ${result.gross_pnl.sum():>14,.0f}")
print(f"Total costs:   ${result.costs.sum():>14,.0f}")
print(f"Max position weight:  {result.weights.abs().max().max():.2%}")
print(f"Max gross exposure:   {result.weights.abs().sum(axis=1).max():.2%}")

# --- entries/exits + tripwire, per asset (any asset going 0 -> nonzero is an entry, all 3 move together) ---
any_on = (result.positions[BASKET].abs() > 1e-9).any(axis=1)
entries_mask = any_on & ~any_on.shift(1).fillna(False)
exits_mask = (~any_on) & any_on.shift(1).fillna(False)
entry_times = result.positions.index[entries_mask]
exit_times = result.positions.index[exits_mask]
n_pairs = min(len(entry_times), len(exit_times))
print(f"\nEntries realized: {len(entry_times):,}   Exits realized: {len(exit_times):,}   Paired: {n_pairs:,}")

all_bp = []
for a in BASKET:
    mid_entry = prices[a].reindex(entry_times[:n_pairs]).values
    mid_exit = prices[a].reindex(exit_times[:n_pairs]).values
    side = np.ones(n_pairs)
    m, t, n = dh.gross_tripwire(mid_entry, mid_exit, side, label=f"Cell 13 GROSS mid-to-mid, {a}")
    all_bp.append(m)
print(f"\nBasket average gross bp/trade (equal-weight across the 3): {np.mean(all_bp):+.3f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(result.equity_curve.index, result.equity_curve.values, color=PAL[0], lw=1.1, label="net equity")
ax.plot(result.equity_curve.index, result.metadata["initial_capital"] + result.gross_pnl.cumsum().values,
        color=PAL[3], lw=1.0, ls="--", label="gross equity (no costs)")
ax.axhline(result.metadata["initial_capital"], color=GRAY, lw=0.8)
ax.legend(loc="upper left", fontsize=9)
ax.set_title(f"x049 Stage 4 — equity curve, {n_pairs:,} realized round trips, real FTMO costs")
fig.tight_layout()
cellplot(fig, 13, "engine_equity")
