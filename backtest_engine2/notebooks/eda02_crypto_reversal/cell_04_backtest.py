# Cell 4 — Raw backtest (Step 3): H7 CrashRebound + H2 VolShockReversal on the VALIDATED panel, TRAIN only
# Stage 5. Backtest · skills/05-backtest.md · Depends on: Cells 1-3
# Decisions (cloud session + user 2026-10-04): entry hour k in {0,1,2,4} UTC; costs ZERO / LOW / HIGH (Cell 3); G = 1.0;
# ann_factor = 8760 (hourly bars); 2019-01-01 -> 2023-03-19 (VAL and SEALED never loaded); positions closed by a missing
# price are COUNTED; yearly tables; the GROSS mid-to-mid tripwire row (data-hygiene rule 2, PROTOCOL).
# User 1a: every run twice - ALL 10 coins, and the 7 with MEASURED FTMO costs (drop BNB, SOL = stand-in; BCH = unverified bars).
# User 2a: per-coin breakdown (net bp per trade, k = 0, LOW cost).
# Prices: FTMO mids (2022+) and Binance last-trade closes validated within ~1-2 bp of Binance's own mid (2019-21).
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.dirname(ROOT)]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from cellplot import cellplot, setup, PAL, GRAY  # noqa: E402
from backtest.costs import Commission, CompositeCostModel, RealizedSpread  # noqa: E402
from backtest.data.panel import DataPanel  # noqa: E402
from backtest.engine.engine import Engine  # noqa: E402
from backtest.metrics import compute_metrics  # noqa: E402
from backtest.metrics.core import sharpe_ratio  # noqa: E402
from data_hygiene import gross_tripwire  # noqa: E402
from eda02_costs import FTMOSwapNightly, rollover_stamps  # noqa: E402
from eda02_strategies import CrashRebound, VolShockReversal  # noqa: E402

setup()
ANN = 8760
START, END = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC")
KS = [0, 1, 2, 4]
prices = pd.read_parquet("prices_close_stamped.parquet")
volume = pd.read_parquet("volume_close_stamped.parquet")
half = {"LOW": pd.read_parquet("half_spread_bp_hourly_LOW.parquet"), "HIGH": pd.read_parquet("half_spread_bp_hourly_HIGH.parquet")}
assert prices.index.max() <= END, "look-ahead guard: a bar past TRAIN end is loaded"
ALL = list(prices.columns)
MEASURED7 = [c for c in ALL if c not in ("BNBUSD", "SOLUSD", "BCHUSD")]
UNIVERSES = {"all10": ALL, "measured7": MEASURED7}
STRATS = {"H7": CrashRebound, "H2": VolShockReversal}


def costs_for(level, cols):
    if level == "ZERO":
        return None
    return CompositeCostModel([RealizedSpread(half_bps=half[level][cols]), Commission(bps=3.25), FTMOSwapNightly(prices.index)])


def closed_by_missing(res, px):
    """positions alive at bar i-1 whose price is missing at bar i -> the engine closes them at the last price"""
    pos_prev = res.positions.shift(1).fillna(0.0)
    miss = px.reindex(res.positions.index).isna()
    return int(((pos_prev != 0) & miss).sum().sum())


FULL_FIELDS = ["total_return", "ann_return", "ann_vol", "sharpe", "sharpe_ci_low", "sharpe_ci_high", "sortino", "calmar",
               "modified_sharpe", "psr", "min_trl", "max_drawdown", "time_under_water", "longest_underwater", "var_5",
               "cvar_5", "hit_rate", "turnover", "margin", "total_costs", "gross_pnl", "beta", "information_ratio",
               "median_cal_year_return", "n_obs"]
bench = prices["BTCUSD"].pct_change(fill_method=None)      # BTC buy-and-hold, hourly: how much is just "long crypto"
runs, full, curves, results = [], [], {}, {}
t0 = time.time()
for uni, cols in UNIVERSES.items():
    panel = DataPanel(prices[cols], volume=volume[cols], check_outliers=False)
    for s_name, S in STRATS.items():
        for k in KS:
            for lvl in ("ZERO", "LOW", "HIGH"):
                res = Engine(panel, S(k=k), costs=costs_for(lvl, cols)).run(start=START, end=END)
                r = res.returns.dropna()
                eq = res.equity_curve
                dd = (eq / eq.cummax() - 1).min()
                n_tr = int((res.trades.abs() > 1e-9).sum().sum())
                runs.append(dict(universe=uni, strat=s_name, k=k, cost=lvl, sharpe=round(sharpe_ratio(r, ann_factor=ANN), 2),
                                 total_ret_pct=round(100 * (eq.iloc[-1] / eq.iloc[0] - 1), 1), max_dd_pct=round(100 * dd, 1),
                                 trades=n_tr, cost_paid_pct=round(100 * res.costs.sum() / eq.iloc[0], 1),
                                 closed_by_missing=closed_by_missing(res, prices[cols])))
                yr = r.groupby(r.index.year).apply(lambda x: sharpe_ratio(x, ann_factor=ANN)).round(2)
                runs[-1].update({f"SR_{y}": v for y, v in yr.items()})
                rep = compute_metrics(res.returns, res.equity_curve, costs=res.costs, trades=res.trades,
                                      benchmark=bench.reindex(res.returns.index), ann_factor=ANN)
                full.append({"universe": uni, "strat": s_name, "k": k, "cost": lvl,
                             **{f: getattr(rep, f) for f in FULL_FIELDS}})
                curves[(uni, s_name, k, lvl)] = eq / eq.iloc[0]
                results[(uni, s_name, k, lvl)] = res
    print(f"  {uni} done ({time.time() - t0:.0f}s)", flush=True)

tab = pd.DataFrame(runs)
tab.to_csv("cell_04_results.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
print("\nRESULTS (TRAIN 2019-01-01 -> 2023-03-19; Sharpe on hourly returns x sqrt(8760); SR_<year> = that year only)")
print(tab.to_string(index=False))
ft = pd.DataFrame(full)
ft.to_csv("cell_04_metrics_full.csv", index=False)
print("\nFULL METRICS (engine compute_metrics; benchmark = BTC buy-and-hold hourly; ann_factor 8760) -> cell_04_metrics_full.csv")
print(ft.round(4).to_string(index=False))


# ---- per-trade table: every (entry bar, coin) position, held to the next rebalance (24h) ----
def trade_table(res, cols, k):
    W = res.weights[cols]
    ent = W.index[(W.index.hour == k)]
    rows = []
    for t in ent:
        w = res.trades.loc[t, cols]
        held = res.positions.loc[t, cols]
        for c in cols:
            if held[c] == 0:
                continue
            t_exit = t + pd.Timedelta("24h")
            pe, px = prices.at[t, c], prices[c].get(t_exit, np.nan)
            side = np.sign(held[c])
            nights = int(rollover_stamps(prices.index[(prices.index > t) & (prices.index <= t_exit)]).sum())
            rows.append(dict(t=t, coin=c, side=side, p_entry=pe, p_exit=px,
                             half_lo_in=half["LOW"].at[t, c], half_lo_out=half["LOW"].at[t_exit, c] if t_exit in half["LOW"].index else np.nan,
                             swap_nights=nights))
    d = pd.DataFrame(rows)
    d["gross_bp"] = d.side * (d.p_exit / d.p_entry - 1) * 1e4
    d["cost_lo_bp"] = d.half_lo_in + d.half_lo_out + 6.5 + d.swap_nights * 1e4 * 0.30 / 365
    d["net_lo_bp"] = d.gross_bp - d.cost_lo_bp
    return d


print("\nTRIPWIRE (data-hygiene rule 2) - per-trade GROSS at our prices, zero cost, k = 0, all 10 coins:")
tw = {}
for s_name in STRATS:
    d = trade_table(results[("all10", s_name, 0, "ZERO")], ALL, 0)
    tw[s_name] = d
    gross_tripwire(d.p_entry, d.p_exit, d.side, label=f"  {s_name} GROSS mid-to-mid (zero-cost)")
    print(f"  {s_name}: positions {len(d):,}, exits with a missing price {int(d.p_exit.isna().sum())}")

print("\nPER-COIN (k = 0, LOW cost, all 10): mean bp per position")
pc = pd.concat({s: d.groupby("coin").agg(positions=("gross_bp", "size"), gross_bp=("gross_bp", "mean"),
                                         cost_bp=("cost_lo_bp", "mean"), net_bp=("net_lo_bp", "mean"),
                                         t_gross=("gross_bp", lambda x: x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 1 else np.nan))
                .round(2) for s, d in tw.items()}, axis=1)
print(pc.to_string())
pc.to_csv("cell_04_per_coin.csv")
for s, d in tw.items():
    yr = d.groupby(d.t.dt.year).agg(positions=("gross_bp", "size"), gross_bp=("gross_bp", "mean"), net_lo_bp=("net_lo_bp", "mean")).round(2)
    print(f"\n{s} per-position by year (k = 0, all 10): source = Binance validated (2019-21) / FTMO mids (2022-23)\n{yr.to_string()}")

import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=False)
for ax, s_name in zip(axes, STRATS):
    for lvl, col in (("ZERO", GRAY), ("LOW", PAL[0]), ("HIGH", PAL[5])):
        for uni, ls in (("all10", "-"), ("measured7", "--")):
            ax.plot(curves[(uni, s_name, 0, lvl)], color=col, ls=ls, lw=1.1, label=f"{lvl} {uni}")
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color=GRAY, lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_title(f"{s_name}, k = 0 (dotted line: Binance -> FTMO prices)", loc="left", fontsize=10)
axes[0].legend(fontsize=7, frameon=False, ncol=2)
fig.suptitle("Cell 4 — equity (log), TRAIN 2019 -> 2023-03-19, G = 1.0", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
cellplot(fig, 4, "equity")
