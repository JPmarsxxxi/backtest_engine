"""Sharpe for trial A, aggregated to CALENDAR DAYS before annualising.

The engine's bars are intraday events (~1,589/yr), not days. compute_metrics defaults to
ann_factor=252, which on a per-bar series would overstate Sharpe by sqrt(1589/252) ~ 2.5x.
Aggregating to days first puts us on the paper's basis (Table 6 is daily, annualised at 252).

Reports GROSS and NET: the paper's 1.73 is gross of transaction costs, so gross is the
like-for-like comparison; net is what the account would actually have done.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import _mim_cache as mc
from backtest.costs import Commission, CompositeCostModel, RealizedSpread
from backtest.data import DataPanel, FieldSpec
from backtest.engine import Engine
from backtest.risk import RiskConfig
from backtest.strategy import Strategy

TRADING_RECENCY = pd.Timedelta(days=7)
PAPER_RISK = RiskConfig(max_position=None, max_gross=1.0, max_net=1.0)


class MarketIntradayMomentum(Strategy):
    def __init__(self, events, size="active", recency=TRADING_RECENCY, risk=PAPER_RISK):
        self.size, self.risk = size, risk
        self.recency_days = int(pd.Timedelta(recency).days)
        self._recency_ns = pd.Timedelta(recency).value
        self._syms = sorted(events["sym"].unique())
        self._sched = {}
        for sym, g in events.groupby("sym"):
            rod = pd.DatetimeIndex(g.loc[g.event == "ROD_END", "utc_time"]).sort_values()
            clo = pd.DatetimeIndex(g.loc[g.event == "CLOSE", "utc_time"]).sort_values()
            self._sched[sym] = (rod.asi8, rod, clo.asi8, clo)
        trade = events[events.event.isin(("ROD_END", "CLOSE"))]["utc_time"]
        self._bars = pd.DatetimeIndex(sorted(trade.unique()))
        self.rebalance_frequency = self._rebalance_dates

    def __repr__(self):
        return (f"MarketIntradayMomentum(size={self.size!r}, recency_days={self.recency_days}, "
                f"max_position={self.risk.max_position}, universe='{','.join(self._syms)}')")

    def required_data(self):
        return {"prices": None}

    def _rebalance_dates(self, dates):
        return dates[dates.isin(self._bars)]

    def generate_weights(self, data, t):
        assets = data.assets
        w = pd.Series(0.0, index=assets)
        tv = pd.Timestamp(t).value
        live, holding = 0, []
        for sym in assets:
            sched = self._sched.get(sym)
            if sched is None:
                continue
            rod_i, rod_t, clo_i, clo_t = sched
            if len(rod_i) == 0:
                continue
            i = int(np.searchsorted(rod_i, tv, side="right")) - 1
            if i < 0 or tv - rod_i[i] > self._recency_ns:
                continue
            live += 1
            j = int(np.searchsorted(clo_i, tv, side="right")) - 1
            if j >= 0 and clo_i[j] >= rod_i[i]:
                continue
            k = int(np.searchsorted(clo_i, rod_i[i], side="left")) - 1
            if k >= 0:
                holding.append((sym, rod_t[i], clo_t[k]))
        if live == 0 or not holding:
            return w
        prices = data.prices
        for sym, entry_t, prev_t in holding:
            pe, pp = prices.at[entry_t, sym], prices.at[prev_t, sym]
            if not (np.isfinite(pe) and np.isfinite(pp)) or pp == 0:
                continue
            w[sym] = (1.0 if pe / pp - 1 > 0 else -1.0) / live
        return w


def stats(r: pd.Series, label: str) -> dict:
    ann_ret, ann_vol = r.mean() * 252, r.std() * np.sqrt(252)
    sr = ann_ret / ann_vol if ann_vol > 0 else np.nan
    curve = (1 + r).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    t = r.mean() / r.std() * np.sqrt(len(r)) if r.std() > 0 else np.nan
    print(f"{label:<24}{ann_ret*100:>9.2f}%{ann_vol*100:>9.2f}%{sr:>9.2f}{t:>8.2f}{dd*100:>10.1f}%")
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sr, "t": t, "maxdd": dd}


def main() -> None:
    prices_raw, spreads_raw, events = mc.load()
    prices = prices_raw.apply(mc.densify)
    spreads = spreads_raw.apply(mc.densify)

    panel = DataPanel(prices, features={"half_bp": spreads},
                      specs={"prices": FieldSpec(lag=0), "half_bp": FieldSpec(lag=0)},
                      check_outliers=False)
    strat = MarketIntradayMomentum(events)
    costs = CompositeCostModel([RealizedSpread(half_bps=spreads), Commission(bps=0.0)])

    res = Engine(panel, strat, costs=costs, liquidity=None, initial_capital=1_000_000).run()

    d_eq = res.equity_curve.resample("1D").last().dropna()
    d_cost = res.costs.resample("1D").sum().reindex(d_eq.index).fillna(0.0)
    r_net = d_eq.pct_change().dropna()
    r_gross = (r_net + (d_cost / d_eq.shift(1)).reindex(r_net.index)).dropna()

    print(f"{'':<24}{'ann ret':>10}{'ann vol':>9}{'Sharpe':>9}{'t':>8}{'max DD':>10}")
    print("-" * 70)
    g = stats(r_gross, "GROSS (pre-cost)")
    n = stats(r_net, "NET (after spread)")
    print("-" * 70)
    print(f"{'PAPER 1/N equity futures':<24}{6.86:>9.2f}%{3.96:>9.2f}%{1.73:>9.2f}"
          f"{'':>8}{'':>10}   gross, 1974-2020")
    print()
    print(f"trading days        : {len(r_net):,}  ({int((r_net != 0).sum()):,} with a position)")
    print(f"final equity        : ${res.equity_curve.iloc[-1]:,.0f} from $1,000,000")
    print(f"costs / gross PnL   : {res.costs.sum() / res.gross_pnl.sum():.2f}x")
    print(f"gross Sharpe vs paper: {g['sharpe']:.2f} vs 1.73  "
          f"({g['sharpe']/1.73*100:.0f}% of the published figure)")


if __name__ == "__main__":
    main()
