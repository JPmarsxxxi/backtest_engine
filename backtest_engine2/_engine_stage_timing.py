"""Time engine stages 1-4 on the #037 FOMC-eve setup. No plots, no notebook.

Answers one question: is a stage-1-4 kill test seconds or minutes?
"""
import sys, time

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")

import numpy as np
import pandas as pd

T = {}
t0 = time.perf_counter()

from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.costs import RealizedSpread, CompositeCostModel
from backtest.engine import Engine

T["imports"] = time.perf_counter() - t0

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SYM, START, CAP = "SPY", "1994-01-01", 100_000.0

# ---------------- Stage 1: data load + panel ----------------
t = time.perf_counter()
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
                  specs={"is_fomc_eve": FieldSpec(lag=0)}, check_outliers=True)
T["stage1_data"] = time.perf_counter() - t

# ---------------- Stage 2: strategy ----------------
t = time.perf_counter()


class FOMCEveOvernight(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)

    def __init__(self, size=1.0):
        self.size = size

    def required_data(self):
        return {"prices": None, "is_fomc_eve": None}

    def generate_weights(self, data, t):
        flag = data.feature("is_fomc_eve").iloc[-1]
        return (flag * self.size).reindex(data.assets).fillna(0.0)


strat = FOMCEveOvernight(size=1.0)
T["stage2_strategy"] = time.perf_counter() - t

# ---------------- Stage 3: costs ----------------
t = time.perf_counter()
sp = pd.read_parquet(rf"{D}\x037_spread_stamps.parquet")
sp["eve_date"] = pd.to_datetime(sp.eve_date)
sp["exit_date"] = pd.to_datetime(sp.exit_date)
entry_stamp = sp.eve_date + pd.Timedelta(hours=16)
exit_stamp = sp.exit_date + pd.Timedelta(hours=9, minutes=30)

half = pd.Series(np.nan, index=panel.dates)
half.loc[half.index.intersection(entry_stamp)] = sp.set_index(entry_stamp).entry_half_bp.reindex(
    half.index.intersection(entry_stamp)).values
half.loc[half.index.intersection(exit_stamp)] = sp.set_index(exit_stamp).exit_half_bp.reindex(
    half.index.intersection(exit_stamp)).values
half = half.fillna(half.median())
spread_frame = pd.DataFrame({"SPX_ON": half.values}, index=panel.dates)
costs = CompositeCostModel([RealizedSpread(half_bps=spread_frame)])
T["stage3_costs"] = time.perf_counter() - t

# ---------------- Stage 4: single-path engine run ----------------
t = time.perf_counter()
engine = Engine(panel, strat, costs=costs, liquidity=None, initial_capital=CAP)
result = engine.run(start=START)
T["stage4_run"] = time.perf_counter() - t

# ---------------- report ----------------
print(f"panel bars      {len(panel.dates):,}")
print(f"events flagged  {int(feat.SPX_ON.sum())}")
print(f"final equity    ${result.equity_curve.iloc[-1]:,.0f}")
print(f"total costs     ${result.costs.sum():,.0f}")
print()
total = sum(T.values())
for k, v in T.items():
    print(f"  {k:<18} {v:8.3f}s   {v/total:5.1%}")
print(f"  {'TOTAL':<18} {total:8.3f}s")
print()
print(f"  stages 1-4 excluding imports: {total - T['imports']:.3f}s")
