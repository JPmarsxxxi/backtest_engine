# === Cell 2 — Stage 2: Strategy class =========================================================
# Zero fitted parameters. The weight IS the feature: long one unit on an FOMC-eve entry stamp,
# flat everywhere else. The exit needs no logic — the next bar is the 09:30 stamp where the flag
# is 0, so the engine closes the position at open_{T+1}, which is exactly the overnight round trip.
# Leverage is deliberately NOT here: risk caps stay at 1.0 so Stage 4 reads the raw unlevered edge.
# Challenge sizing is a Stage 5 risk-overlay decision made against modelled FTMO rules.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from cellplot import cellplot, PAL, GRAY


class FOMCEveOvernight(Strategy):
    """Long the index overnight when the NEXT session is a scheduled FOMC announcement day."""

    rebalance_frequency = "daily"        # alias for EVERY bar in dates -> both 16:00 and 09:30 stamps
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)   # default max_position=0.20 would clip 5x

    def __init__(self, size: float = 1.0):
        self.size = size

    def __repr__(self):
        return f"FOMCEveOvernight(size={self.size})"

    def required_data(self):
        return {"prices": None, "is_fomc_eve": None}

    def generate_weights(self, data, t):
        flag = data.feature("is_fomc_eve").iloc[-1]
        return (flag * self.size).reindex(data.assets).fillna(0.0)


strat = FOMCEveOvernight(size=1.0)

# ---- dry-run the strategy over every bar (no engine, no costs — just what it PROPOSES) --------
rb = strat.rebalance_dates(panel.dates)
w = pd.Series({t: strat.generate_weights(panel.as_of(t), t).get("SPX_ON", 0.0) for t in rb})

held = w > 0
nxt_zero = np.r_[(w.values[1:] == 0), True]          # is the bar AFTER each held bar flat?
at_entry = w.index[held].hour == 16

print(strat)
print(f"rebalance bars      {len(rb):,} of {len(panel.dates):,} panel bars")
print(f"bars with weight>0  {int(held.sum())}   (Cell 1 flagged {int(feat.SPX_ON.sum())} eves)")
print(f"all entries at 16:00 stamp?      {bool(at_entry.all())}")
print(f"every hold exactly ONE bar long? {bool(nxt_zero[held.values].all())}")
print(f"max weight {w.max():.2f}   mean weight {w.mean():.4f}   "
      f"time invested {held.mean():.2%} of bars")

per_yr = held.groupby(w.index.year).sum()
print(f"events/yr  median {per_yr.median():.0f}  min {per_yr.min()}  max {per_yr.max()}")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))

z = w.loc["2024-01-01":"2024-05-01"]
ax[0].step(z.index, z.values, where="post", color=PAL[0], lw=1.4)
ax[0].fill_between(z.index, 0, z.values, step="post", color=PAL[0], alpha=0.25)
ax[0].set_ylim(-0.05, 1.15)
ax[0].set_ylabel("proposed weight")
ax[0].set_title("Flat except for one-bar spikes (Jan-Apr 2024)", fontsize=10.5)
ax[0].tick_params(axis="x", rotation=30, labelsize=8)

ax[1].bar(per_yr.index, per_yr.values, color=PAL[0])
ax[1].axhline(8, color=GRAY, ls="--", lw=1.2)
ax[1].text(per_yr.index[0], 9.4, "8 scheduled meetings/yr", color=GRAY, fontsize=8)
ax[1].set_ylim(0, 10.6)
ax[1].set_ylabel("events traded")
ax[1].set_title("Coverage is complete, not cherry-picked", fontsize=10.5)
ax[1].tick_params(axis="x", rotation=45, labelsize=8)

fig.suptitle(f"{int(held.sum())} trades in {len(per_yr)} years (~{per_yr.median():.0f}/yr), "
             f"every one exactly one bar; invested {held.mean():.1%} of the time",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 2, "weight_path")
