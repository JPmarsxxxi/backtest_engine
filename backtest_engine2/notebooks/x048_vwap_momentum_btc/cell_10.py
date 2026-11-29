# =================================================================================================
# x048 CELL 10 — ENGINE STAGE 2: STRATEGY CLASS
#
# Long-only, single-asset (BTCUSD) VWAP-reversal. Enters full notional when the causal PIT-safe
# dist <= thresh_lo (extreme downside dislocation from the trailing 4h VWAP) while flat; holds for
# hold_bars (48 = 4h) tracked as bar-count state on self; flattens after that regardless of signal.
#
# rebalance_frequency = "daily" -- per skills/02-strategy.md 2.1, this built-in alias means EVERY BAR
# in `dates` (source: backtest/strategy/base.py:67-68), which at 5m resolution is what we want: the
# strategy must be consulted every bar to track its own hold-timer and fire new entries promptly.
#
# Full notional (100%) per trade -- user decision -- via an explicit RiskConfig overriding the
# DEFAULT_RISK_CONFIG's +-20% per-asset cap, which would otherwise silently clip this single-asset
# book down to 20% exposure.

import pandas as pd
from backtest.strategy import Strategy
from backtest.risk import RiskConfig

ASSET = "BTCUSD"


class VwapReversalStrategy(Strategy):
    """Long-only: enter full notional on extreme (rolling 90d 1%ile) downside VWAP dislocation,
    hold hold_bars, then flatten."""
    rebalance_frequency = "daily"  # every bar, source: backtest/strategy/base.py:67-68
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0)  # full notional, single asset

    def __init__(self, hold_bars: int = 48):
        self.hold_bars = hold_bars
        self.in_position = False
        self.bars_since_entry = 0

    def __repr__(self):
        return f"VwapReversalStrategy(hold_bars={self.hold_bars})"

    def required_data(self):
        return {"prices": None, "dist": None, "thresh_lo": None}

    def generate_weights(self, data, t):
        if self.in_position:
            self.bars_since_entry += 1
            if self.bars_since_entry >= self.hold_bars:
                self.in_position = False
                return pd.Series(0.0, index=data.assets)
            return pd.Series(1.0, index=[ASSET]).reindex(data.assets).fillna(0.0)

        dist_series = data.feature("dist")[ASSET]
        thresh_series = data.feature("thresh_lo")[ASSET]
        if len(dist_series) == 0 or len(thresh_series) == 0:
            return pd.Series(0.0, index=data.assets)
        dist_now = dist_series.iloc[-1]
        thresh_now = thresh_series.iloc[-1]
        if pd.notna(dist_now) and pd.notna(thresh_now) and dist_now <= thresh_now:
            self.in_position = True
            self.bars_since_entry = 0
            return pd.Series(1.0, index=[ASSET]).reindex(data.assets).fillna(0.0)
        return pd.Series(0.0, index=data.assets)


strat = VwapReversalStrategy(hold_bars=48)
print(strat)
n_rebal = len(strat.rebalance_dates(panel.dates))
years = (panel.dates[-1] - panel.dates[0]).days / 365.25
print(f"Rebalances: {n_rebal:,} of {len(panel.dates):,} bars total "
      f"({'MATCH -> every bar' if n_rebal == len(panel.dates) else 'MISMATCH'})")
print(f"Panel span: {years:.2f} years")
print(f"required_data(): {strat.required_data()}")
print(f"risk: {strat.risk}")

# --- fast pre-Stage-4 sanity: replicate the exact state machine over numpy arrays -------------------
# NOT a call through data.as_of()/generate_weights() -- that per-bar DataView loop over 338k 5m bars
# would be extremely slow and isn't needed to sanity-check the state machine's own logic, which reads
# only dist/thresh_lo (already validated PIT-safe in Cell 9). Stage 4 runs the real Engine.run() loop.
dist_arr = feat_dist[ASSET].values
thresh_arr = feat_thresh[ASSET].values
n = len(dist_arr)
w = np.zeros(n)
in_pos, bars_since = False, 0
n_entries = 0
for i in range(n):
    if in_pos:
        bars_since += 1
        if bars_since >= strat.hold_bars:
            in_pos = False
            w[i] = 0.0
        else:
            w[i] = 1.0
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            w[i] = 1.0
            n_entries += 1
        else:
            w[i] = 0.0

print(f"\nSTATE-MACHINE SANITY (bypasses DataView loop, same logic):")
print(f"  entries ................ {n_entries:,}")
print(f"  bars in position ....... {int((w != 0).sum()):,}  ({100*(w != 0).mean():.2f}% of bars)")
print(f"  avg hold realized ...... {(w != 0).sum() / max(n_entries, 1):.1f} bars (target {strat.hold_bars})")

fig, ax = plt.subplots(figsize=(13, 3.2))
sample_slice = slice(200000, 210000)  # a representative ~5-week window
ax.plot(prices.index[sample_slice], w[sample_slice], color=PAL[0], lw=1.0)
ax.set_ylim(-0.1, 1.1)
ax.set_ylabel("target weight")
ax.set_title(f"Strategy state machine, sample window ({n_entries:,} entries over the full {years:.1f}yr panel)")
fig.tight_layout()
cellplot(fig, 10, "strategy_sanity")
