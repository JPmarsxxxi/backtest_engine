# =================================================================================================
# x049 CELL 11 — ENGINE STAGE 2: STRATEGY CLASS
#
# Equal-weight long across DOGE/ADA/XRP (1/3 each, 100% gross combined), triggered by BTC's dist <=
# thresh_lo (extreme downside dislocation from its 4h VWAP). Hold 48 HOURS then flatten. Same
# bar-count hold-timer pattern as #048's VwapReversalStrategy.

import pandas as pd
from backtest.strategy import Strategy
from backtest.risk import RiskConfig

BASKET = ["DOGEUSD", "ADAUSD", "XRPUSD"]
W = 1.0 / len(BASKET)


class BtcPropagationStrategy(Strategy):
    """Equal-weight long DOGE/ADA/XRP on BTC extreme downside dislocation; hold hold_hours, flatten."""
    rebalance_frequency = "daily"  # every bar, source: backtest/strategy/base.py:67-68
    risk = RiskConfig(max_position=0.40, max_gross=1.0, max_net=1.0)

    def __init__(self, hold_hours: int = 48):
        self.hold_hours = hold_hours
        self.in_position = False
        self.bars_since_entry = 0

    def __repr__(self):
        return f"BtcPropagationStrategy(hold_hours={self.hold_hours})"

    def required_data(self):
        return {"prices": None, "dist": None, "thresh_lo": None}

    def generate_weights(self, data, t):
        if self.in_position:
            self.bars_since_entry += 1
            if self.bars_since_entry >= self.hold_hours:
                self.in_position = False
                return pd.Series(0.0, index=data.assets)
            return pd.Series(W, index=BASKET).reindex(data.assets).fillna(0.0)

        dist_now = data.feature("dist")[BASKET[0]].iloc[-1]
        thresh_now = data.feature("thresh_lo")[BASKET[0]].iloc[-1]
        if pd.notna(dist_now) and pd.notna(thresh_now) and dist_now <= thresh_now:
            self.in_position = True
            self.bars_since_entry = 0
            return pd.Series(W, index=BASKET).reindex(data.assets).fillna(0.0)
        return pd.Series(0.0, index=data.assets)


strat = BtcPropagationStrategy(hold_hours=48)
print(strat)
n_rebal = len(strat.rebalance_dates(panel.dates))
print(f"Rebalances: {n_rebal:,} of {len(panel.dates):,} bars ({'MATCH -> every bar' if n_rebal == len(panel.dates) else 'MISMATCH'})")
print(f"required_data(): {strat.required_data()}")
print(f"risk: {strat.risk}")

# --- fast pre-Stage-4 sanity: replicate the state machine over numpy arrays -------------------------
import numpy as np
dist_arr = dist.values
thresh_arr = thresh_lo.values
n = len(dist_arr)
w_flag = np.zeros(n)
in_pos, bars_since = False, 0
n_entries = 0
for i in range(n):
    if in_pos:
        bars_since += 1
        if bars_since >= strat.hold_hours:
            in_pos = False
            w_flag[i] = 0.0
        else:
            w_flag[i] = 1.0
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            w_flag[i] = 1.0
            n_entries += 1
        else:
            w_flag[i] = 0.0

print(f"\nSTATE-MACHINE SANITY: entries={n_entries:,}  bars-in-position={int((w_flag!=0).sum()):,} "
      f"({100*(w_flag!=0).mean():.2f}% of bars)  avg hold={((w_flag!=0).sum()/max(n_entries,1)):.1f}h (target {strat.hold_hours}h)")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL
fig, ax = plt.subplots(figsize=(13, 3.0))
sample = slice(9000, 10500)
ax.plot(prices.index[sample], w_flag[sample], color=PAL[0], lw=1.0)
ax.set_ylim(-0.1, 1.1)
ax.set_title(f"x049 strategy state machine, sample window ({n_entries:,} entries over full panel)")
fig.tight_layout()
cellplot(fig, 11, "strategy_sanity")
