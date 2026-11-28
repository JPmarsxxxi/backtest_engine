# =================================================================================================
# x049 CELL 23 (v2, PARALLELIZED) — STAGE 8 CORRECTED: random-entry-TIMING null, real Engine, real costs
#
# v1 ran 400 single-path Engine loops SEQUENTIALLY and was still far from done after 3+ hours of
# CPU time -- a design mistake, not a broken computation. These 400 replicates are embarrassingly
# parallel (this is exactly why MultiPathEngine/MonteCarloEngine use joblib.Parallel internally).
# Fixed here with joblib; N_REPS trimmed 200->100 per strategy (still gives 1% p-value granularity).

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.engine import Engine

N_REPS = 100
HOLD = 48
N_BARS = len(panel.dates)
WARMUP_BARS = 1082
N_ENTRIES_REAL = 113
ANN_FACTOR_H = 24 * 365.25


def random_entry_bars(n_entries, n_bars, hold, warmup, seed):
    rng = np.random.default_rng(seed)
    valid_range = n_bars - warmup - hold - 1
    entries = []
    occupied_until = -1
    candidates = rng.integers(warmup, warmup + valid_range, size=n_entries * 20)
    for c in np.sort(candidates):
        if c > occupied_until:
            entries.append(c)
            occupied_until = c + hold
        if len(entries) == n_entries:
            break
    return np.array(entries)


class RandomTimingStrategy(Strategy):
    """Same hold-timer shape as the real strategy, but entries fire at PRE-DRAWN random bars."""
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0)

    def __init__(self, entry_bars, hold_hours, asset_list):
        self.entry_bars = set(entry_bars.tolist())
        self.hold_hours = hold_hours
        self.asset_list = asset_list
        self.w_each = 1.0 / len(asset_list)
        self.in_position = False
        self.bars_since_entry = 0
        self._i = -1

    def __repr__(self):
        return f"RandomTimingStrategy(n_entries={len(self.entry_bars)}, hold_hours={self.hold_hours})"

    def required_data(self):
        return {"prices": None}

    def generate_weights(self, data, t):
        self._i += 1
        if self.in_position:
            self.bars_since_entry += 1
            if self.bars_since_entry >= self.hold_hours:
                self.in_position = False
                return pd.Series(0.0, index=data.assets)
            return pd.Series(self.w_each, index=self.asset_list).reindex(data.assets).fillna(0.0)
        if self._i in self.entry_bars:
            self.in_position = True
            self.bars_since_entry = 0
            return pd.Series(self.w_each, index=self.asset_list).reindex(data.assets).fillna(0.0)
        return pd.Series(0.0, index=data.assets)


def _run_one_null(seed, panel_, asset_list, cost_model, n_bars, hold, warmup, n_entries, initial_capital):
    entries = random_entry_bars(n_entries, n_bars, hold, warmup, seed)
    rs = RandomTimingStrategy(entries, hold, asset_list)
    eng = Engine(panel_, rs, costs=cost_model, liquidity=None, initial_capital=initial_capital)
    res = eng.run(start=panel_.dates[warmup])
    r = res.returns.dropna().to_numpy()
    return r.mean() / r.std() * np.sqrt(ANN_FACTOR_H) if r.std() > 0 else 0.0


def run_null_parallel(n_reps, asset_list, cost_model, label, base_seed):
    print(f"  {label}: dispatching {n_reps} parallel reps...")
    sharpes = Parallel(n_jobs=-1)(
        delayed(_run_one_null)(base_seed + i, panel, asset_list, cost_model,
                                N_BARS, HOLD, WARMUP_BARS, N_ENTRIES_REAL, 1_000_000.0)
        for i in range(n_reps)
    )
    return np.array(sharpes)

print("Running random-timing null for BASKET (100 reps, parallel)...")
null_basket = run_null_parallel(N_REPS, BASKET, costs, "basket", base_seed=1000)
print("Running random-timing null for ADA-only (100 reps, parallel)...")
null_ada = run_null_parallel(N_REPS, [ASSET_ADA], costs_ada, "ada", base_seed=2000)

real_sharpe_basket = rep_basket.sharpe
real_sharpe_ada = rep_ada.sharpe
p_basket = (null_basket >= real_sharpe_basket).mean()
p_ada = (null_ada >= real_sharpe_ada).mean()

print(f"\nBASKET:   real Sharpe {real_sharpe_basket:.3f}  |  random-timing null: mean={null_basket.mean():+.3f} "
      f"sd={null_basket.std():.3f}  |  p(null>=real) = {p_basket:.3f}  ({int((null_basket>=real_sharpe_basket).sum())}/{N_REPS} beat real)")
print(f"ADA-ONLY: real Sharpe {real_sharpe_ada:.3f}  |  random-timing null: mean={null_ada.mean():+.3f} "
      f"sd={null_ada.std():.3f}  |  p(null>=real) = {p_ada:.3f}  ({int((null_ada>=real_sharpe_ada).sum())}/{N_REPS} beat real)")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].hist(null_basket, bins=25, color=PAL[0], alpha=0.7)
axes[0].axvline(real_sharpe_basket, color="black", lw=2, label=f"real ({real_sharpe_basket:.2f})")
axes[0].legend(fontsize=9)
axes[0].set_title(f"Basket — random-timing null (n={N_REPS}), p={p_basket:.3f}")
axes[1].hist(null_ada, bins=25, color=PAL[1], alpha=0.7)
axes[1].axvline(real_sharpe_ada, color="black", lw=2, label=f"real ({real_sharpe_ada:.2f})")
axes[1].legend(fontsize=9)
axes[1].set_title(f"ADA-only — random-timing null (n={N_REPS}), p={p_ada:.3f}")
fig.tight_layout()
cellplot(fig, 23, "stage8_corrected_null")
