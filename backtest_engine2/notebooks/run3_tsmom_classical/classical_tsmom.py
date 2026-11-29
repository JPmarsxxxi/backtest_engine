"""
Classical Moskowitz-style TSMOM baseline used by both Gate-E-passed run3 specs.

SCOPE (loud):
  - NOT Lim Sharpe-LSTM primary (a-1904-04912)
  - NOT Pollok Transformer/LSTM end-to-end policy (a-2607-00475)
  - IS the 12-month sign TSMOM baseline both papers compare against
  - Universe: Pollok's 16 CME yfinance tickers (paper: Barchart continuous; we use yfinance)
  - Weights: long/short by sign of trailing 12m return, unit gross exposure, daily rebalance
  - Costs: 2 bp per unit turnover (Pollok λ), LiquidityCap on
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.strategy import Strategy


class ClassicalTsmom12m(Strategy):
    rebalance_frequency = "daily"

    def __init__(self, lookback_days=252, min_history=260, bars_per_year=252):
        self.lookback_days = int(lookback_days)
        self.min_history = int(min_history)
        self.bars_per_year = int(bars_per_year)

    def __repr__(self):
        return f"ClassicalTsmom12m(lookback_days={self.lookback_days})"

    def required_data(self):
        return {"prices": None}

    def generate_weights(self, data, t) -> pd.Series:
        px = data.prices
        assets = list(data.assets)
        zero = pd.Series(0.0, index=assets)
        if t not in px.index:
            return zero
        i = px.index.get_loc(t)
        if isinstance(i, slice) or i < self.min_history:
            return zero
        window = px.iloc[i - self.lookback_days : i + 1]
        # trailing 12m simple return per asset (need both ends finite)
        start = window.iloc[0]
        end = window.iloc[-1]
        rets = (end / start) - 1.0
        rets = rets.replace([np.inf, -np.inf], np.nan).dropna()
        if rets.empty:
            return zero
        # sign momentum; skip flat
        sig = np.sign(rets)
        sig = sig[sig != 0]
        if sig.empty:
            return zero
        # unit gross exposure
        w = sig / sig.abs().sum()
        out = zero.copy()
        out.update(w.reindex(assets).fillna(0.0))
        return out
