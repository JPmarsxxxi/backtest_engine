# Lightweight re-load of cell_23's definitions only (no expensive run), for reuse in cell_28.
import numpy as np
import pandas as pd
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

print("cell_23 defs reloaded (lightweight, no run).")
