# =================================================================================================
# x049 CELL 24 — CPCV FIX: segment-aware strategies (detect a non-contiguous jump in t -> reset the
# hold-timer state instead of silently carrying a "still in position" belief across a boundary the
# ENGINE already reset positions/cash at). skills/07-multipath.md 4.1: the same strategy instance
# is reused across all contiguous segments WITHIN one split (only deep-copied once per split, not
# per segment) -- so a trade open when segment 1 ends corrupts segment 2's first ~47 bars unless the
# strategy itself notices the gap.

import numpy as np
import pandas as pd
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.splitters import CombinatorialPurgedCV
from backtest.engine import MultiPathEngine

EXPECTED_STEP = pd.Timedelta(hours=1)
GAP_TOL = pd.Timedelta(hours=1.5)  # anything bigger than 1.5x the bar spacing = a new segment


class BtcPropagationStrategyV2(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=0.40, max_gross=1.0, max_net=1.0)

    def __init__(self, hold_hours: int = 48):
        self.hold_hours = hold_hours
        self.in_position = False
        self.bars_since_entry = 0
        self._last_t = None

    def __repr__(self):
        return f"BtcPropagationStrategyV2(hold_hours={self.hold_hours})"

    def required_data(self):
        return {"prices": None, "dist": None, "thresh_lo": None}

    def generate_weights(self, data, t):
        if self._last_t is not None and (t - self._last_t) > GAP_TOL:
            self.in_position = False
            self.bars_since_entry = 0
        self._last_t = t

        if self.in_position:
            self.bars_since_entry += 1
            if self.bars_since_entry >= self.hold_hours:
                self.in_position = False
                return pd.Series(0.0, index=data.assets)
            return pd.Series(1.0 / len(BASKET), index=BASKET).reindex(data.assets).fillna(0.0)

        dist_now = data.feature("dist")[BASKET[0]].iloc[-1]
        thresh_now = data.feature("thresh_lo")[BASKET[0]].iloc[-1]
        if pd.notna(dist_now) and pd.notna(thresh_now) and dist_now <= thresh_now:
            self.in_position = True
            self.bars_since_entry = 0
            return pd.Series(1.0 / len(BASKET), index=BASKET).reindex(data.assets).fillna(0.0)
        return pd.Series(0.0, index=data.assets)


class AdaPropagationStrategyV2(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0)

    def __init__(self, hold_hours: int = 48):
        self.hold_hours = hold_hours
        self.in_position = False
        self.bars_since_entry = 0
        self._last_t = None

    def __repr__(self):
        return f"AdaPropagationStrategyV2(hold_hours={self.hold_hours})"

    def required_data(self):
        return {"prices": None, "dist": None, "thresh_lo": None}

    def generate_weights(self, data, t):
        if self._last_t is not None and (t - self._last_t) > GAP_TOL:
            self.in_position = False
            self.bars_since_entry = 0
        self._last_t = t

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


splitter = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=48, embargo_pct=0.01)
print(f"Splits: {splitter.n_splits()}   Paths: {splitter.n_paths()}")

mp_basket_v2 = MultiPathEngine(panel, BtcPropagationStrategyV2(hold_hours=48), splitter, costs=costs,
                                liquidity=None, initial_capital=1_000_000.0).run(n_jobs=-1)
mp_ada_v2 = MultiPathEngine(panel, AdaPropagationStrategyV2(hold_hours=48), splitter, costs=costs_ada,
                             liquidity=None, initial_capital=1_000_000.0).run(n_jobs=-1)

agg_basket_v2 = mp_basket_v2.aggregate_metrics()
agg_ada_v2 = mp_ada_v2.aggregate_metrics()

print("\nCPCV v2 (segment-aware) vs v1 (original, buggy carry-over) vs single-path:")
print(f"{'metric':<16}{'basket v1':>12}{'basket v2':>12}{'basket 1-path':>15}"
      f"{'ada v1':>10}{'ada v2':>10}{'ada 1-path':>13}")
for k, v1b, v1a, sp_b, sp_a in [("sharpe", 0.087, 0.130, rep_basket.sharpe, rep_ada.sharpe),
                                  ("max_drawdown", 0.564, 0.651, rep_basket.max_drawdown, rep_ada.max_drawdown)]:
    print(f"{k:<16}{v1b:>12.3f}{agg_basket_v2[f'{k}_mean']:>12.3f}{sp_b:>15.3f}"
          f"{v1a:>10.3f}{agg_ada_v2[f'{k}_mean']:>10.3f}{sp_a:>13.3f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for c in mp_basket_v2.path_equity.columns:
    axes[0].plot(mp_basket_v2.path_equity.index, mp_basket_v2.path_equity[c], color=PAL[0], alpha=0.6, lw=1.0)
axes[0].axhline(1_000_000, color=GRAY, lw=0.8)
axes[0].set_title(f"Basket v2 (segment-aware) — 5 CPCV paths, Sharpe mean={agg_basket_v2['sharpe_mean']:.3f}")
for c in mp_ada_v2.path_equity.columns:
    axes[1].plot(mp_ada_v2.path_equity.index, mp_ada_v2.path_equity[c], color=PAL[1], alpha=0.6, lw=1.0)
axes[1].axhline(1_000_000, color=GRAY, lw=0.8)
axes[1].set_title(f"ADA-only v2 (segment-aware) — 5 CPCV paths, Sharpe mean={agg_ada_v2['sharpe_mean']:.3f}")
fig.tight_layout()
cellplot(fig, 24, "cpcv_fixed")
