# =================================================================================================
# x048 CELL 12 — ENGINE STAGE 4: SINGLE-PATH RUN
#
# WARMUP: skip the first 13,006 bars (Cell 9's measured thresh_lo NaN count) so the strategy has a
# valid rolling-90d threshold at its first decision.
#
# Mandatory gross mid-to-mid tripwire (PROTOCOL section 6): per-trade gross bp at TRUE mids, ZERO
# costs, using the engine's own realized entry/exit prices. If net looks fine while this reads ~0,
# the edge is quote mechanics, not signal.

import numpy as np
import pandas as pd
from backtest.engine import Engine
import data_hygiene as dh

WARMUP_BARS = 13006

engine = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=1_000_000.0)
result = engine.run(start=panel.dates[WARMUP_BARS])

print(f"Bars:          {len(result.equity_curve):,}  (panel has {len(panel.dates):,}, warmup skipped {WARMUP_BARS:,})")
print(f"Rebalances:    {result.metadata['n_rebalances']:,}")
print(f"Date range:    {result.metadata['start']} -> {result.metadata['end']}")
print(f"Initial:       ${result.metadata['initial_capital']:>14,.0f}")
print(f"Final equity:  ${result.equity_curve.iloc[-1]:>14,.0f}")
print(f"Total return:  {(result.equity_curve.iloc[-1] / result.metadata['initial_capital'] - 1):+.2%}")
print(f"Total PnL (net): ${result.pnl.sum():>14,.0f}")
print(f"Total PnL (gross): ${result.gross_pnl.sum():>14,.0f}")
print(f"Total costs:   ${result.costs.sum():>14,.0f}")
print(f"Max position weight:  {result.weights.abs().max().max():.2%}")
print(f"Max gross exposure:   {result.weights.abs().sum(axis=1).max():.2%}")

# --- entries/exits from the engine's own realized positions, for the tripwire ----------------------
pos = result.positions[ASSET]
is_on = pos.abs() > 1e-9
entries_mask = is_on & ~is_on.shift(1).fillna(False)
exits_mask = (~is_on) & is_on.shift(1).fillna(False)
entry_times = pos.index[entries_mask]
exit_times = pos.index[exits_mask]
n_pairs = min(len(entry_times), len(exit_times))
print(f"\nEntries realized: {len(entry_times):,}   Exits realized: {len(exit_times):,}   Paired: {n_pairs:,}")

true_prices = panel.prices[ASSET]
mid_entry = true_prices.reindex(entry_times[:n_pairs]).values
mid_exit = true_prices.reindex(exit_times[:n_pairs]).values
side = np.ones(n_pairs)  # long only

m_bp, t_stat, n_tw = dh.gross_tripwire(mid_entry, mid_exit, side, label="Cell 12 GROSS mid-to-mid (zero-cost)")

fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(result.equity_curve.index, result.equity_curve.values, color=PAL[0], lw=1.1, label="net equity")
ax.plot(result.equity_curve.index, result.metadata["initial_capital"] + result.gross_pnl.cumsum().values,
        color=PAL[3], lw=1.0, ls="--", label="gross equity (no costs)")
ax.axhline(result.metadata["initial_capital"], color=GRAY, lw=0.8)
ax.legend(loc="upper left", fontsize=9)
ax.set_title(f"x048 Stage 4 — equity curve, {n_pairs:,} realized round trips, real FTMO costs")
fig.tight_layout()
cellplot(fig, 12, "engine_equity")
