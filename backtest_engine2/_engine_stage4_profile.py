"""Where do the 23s go, and what would the hand-rolled screen have cost?"""
import sys, time, cProfile, pstats, io

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.costs import RealizedSpread, CompositeCostModel
from backtest.engine import Engine

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
START, CAP = "1994-01-01", 100_000.0

px = pd.read_parquet(rf"{D}\spy_daily.parquet")
px = px[px.index >= START]
if px.index[-1].date() >= pd.Timestamp.now().date():
    px = px.iloc[:-1]
cal = pd.read_parquet(rf"{D}\macro_event_calendar.parquet")
cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
fomc = set(cal.loc[cal.event == "FOMC", "date"])

d_now, d_nxt = px.index[:-1], px.index[1:]
close_T, open_next = px.close.values[:-1], px.open.values[1:]
stamps = np.empty(2 * len(d_now), dtype="datetime64[ns]")
vals = np.empty(2 * len(d_now))
stamps[0::2] = (d_now + pd.Timedelta(hours=16)).values
stamps[1::2] = (d_nxt + pd.Timedelta(hours=9, minutes=30)).values
vals[0::2], vals[1::2] = close_T, open_next
prices = pd.DataFrame({"SPX_ON": vals}, index=pd.DatetimeIndex(stamps)).sort_index()
prices = prices[~prices.index.duplicated(keep="first")]
eve_entry = pd.Series(False, index=pd.DatetimeIndex(stamps[0::2]))
eve_entry[:] = d_nxt.isin(fomc)
flag = pd.Series(0.0, index=prices.index)
flag.loc[flag.index.intersection(eve_entry.index[eve_entry.values])] = 1.0
feat = pd.DataFrame({"SPX_ON": flag.values}, index=prices.index)
panel = DataPanel(prices, volume=None, features={"is_fomc_eve": feat},
                  specs={"is_fomc_eve": FieldSpec(lag=0)}, check_outliers=False)


class FOMCEveOvernight(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)
    def __init__(self, size=1.0): self.size = size
    def required_data(self): return {"prices": None, "is_fomc_eve": None}
    def generate_weights(self, data, t):
        return (data.feature("is_fomc_eve").iloc[-1] * self.size).reindex(data.assets).fillna(0.0)


strat = FOMCEveOvernight()
half = pd.Series(0.4, index=panel.dates)
costs = CompositeCostModel([RealizedSpread(half_bps=pd.DataFrame({"SPX_ON": half.values},
                                                                 index=panel.dates))])

# ---------- profile the engine run ----------
pr = cProfile.Profile()
pr.enable()
Engine(panel, strat, costs=costs, liquidity=None, initial_capital=CAP).run(start=START)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18)
out = s.getvalue()
print("\n".join(out.splitlines()[4:30]))

# ---------- the hand-rolled equivalent ----------
t = time.perf_counter()
on_bp = (open_next / close_T - 1) * 1e4
eve = d_nxt.isin(fomc)
keep = np.isfinite(on_bp)
edge = on_bp[eve & keep].mean()
base = on_bp[~eve & keep].mean()
a, b = on_bp[eve & keep], on_bp[~eve & keep]
tstat = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
hand = time.perf_counter() - t
print(f"\nhand-rolled screen: {edge:+.2f} bp vs {base:+.2f} baseline, "
      f"Welch t {tstat:+.2f}, n={len(a)}")
print(f"hand-rolled time:   {hand*1000:.2f} ms")
