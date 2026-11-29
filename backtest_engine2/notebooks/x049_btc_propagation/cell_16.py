# =================================================================================================
# x049 CELL 16 — REBUILD: ADA-ONLY STRATEGY (Stage 2 revised)
#
# Cell 15 showed only ADA's excess survives the per-event beta control (DOGE was 2 outlier events,
# XRP showed nothing). Rebuild as single-asset ADA, full notional, same 48h hold / same BTC trigger.

import pandas as pd
from backtest.strategy import Strategy
from backtest.risk import RiskConfig

ASSET_ADA = "ADAUSD"


class AdaPropagationStrategy(Strategy):
    """Long-only ADA on BTC extreme downside dislocation; hold hold_hours, flatten."""
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0)

    def __init__(self, hold_hours: int = 48):
        self.hold_hours = hold_hours
        self.in_position = False
        self.bars_since_entry = 0

    def __repr__(self):
        return f"AdaPropagationStrategy(hold_hours={self.hold_hours})"

    def required_data(self):
        return {"prices": None, "dist": None, "thresh_lo": None}

    def generate_weights(self, data, t):
        if self.in_position:
            self.bars_since_entry += 1
            if self.bars_since_entry >= self.hold_hours:
                self.in_position = False
                return pd.Series(0.0, index=data.assets)
            return pd.Series(1.0, index=[ASSET_ADA]).reindex(data.assets).fillna(0.0)

        dist_now = data.feature("dist")[ASSET_ADA].iloc[-1]
        thresh_now = data.feature("thresh_lo")[ASSET_ADA].iloc[-1]
        if pd.notna(dist_now) and pd.notna(thresh_now) and dist_now <= thresh_now:
            self.in_position = True
            self.bars_since_entry = 0
            return pd.Series(1.0, index=[ASSET_ADA]).reindex(data.assets).fillna(0.0)
        return pd.Series(0.0, index=data.assets)


strat_ada = AdaPropagationStrategy(hold_hours=48)
print(strat_ada)
n_rebal = len(strat_ada.rebalance_dates(panel.dates))
print(f"Rebalances: {n_rebal:,} of {len(panel.dates):,} bars ({'MATCH' if n_rebal == len(panel.dates) else 'MISMATCH'})")
print(f"required_data(): {strat_ada.required_data()}")
print(f"risk: {strat_ada.risk}")

import numpy as np
dist_arr = dist.values
thresh_arr = thresh_lo.values
n = len(dist_arr)
n_entries = 0
in_pos, bars_since = False, 0
for i in range(n):
    if in_pos:
        bars_since += 1
        if bars_since >= strat_ada.hold_hours:
            in_pos = False
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            n_entries += 1
print(f"\nSame trigger as the basket version (BTC's own dislocation) -> entries: {n_entries:,} (same count, ADA is one of the same 3 legs)")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL
w_flag = np.zeros(n)
in_pos, bars_since = False, 0
for i in range(n):
    if in_pos:
        bars_since += 1
        w_flag[i] = 1.0 if bars_since < strat_ada.hold_hours else 0.0
        if bars_since >= strat_ada.hold_hours:
            in_pos = False
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            w_flag[i] = 1.0
fig, ax = plt.subplots(figsize=(13, 3.0))
sample = slice(9000, 10500)
ax.plot(prices.index[sample], w_flag[sample], color=PAL[1], lw=1.0)
ax.set_ylim(-0.1, 1.1)
ax.set_title(f"x049 ADA-only strategy state machine, sample window ({n_entries:,} entries)")
fig.tight_layout()
cellplot(fig, 16, "ada_strategy_sanity")
