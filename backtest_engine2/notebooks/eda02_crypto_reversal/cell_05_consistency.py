# Cell 5 — Signal consistency (Step 5 diagnostic): IR (Finding Alphas sense), rolling IR, monthly hit rate, daily IC
# Stage 6. Diagnostics · Depends on: Cells 1-4
# Decisions (user, 2026-10-04): H7 only, k = 0, LOW cost, both universes (all10, measured7). TRAIN only.
#   IR      = mean / std of DAILY strategy returns (UTC day 00:00 -> 00:00, = the k=0 holding period); also x sqrt(365)
#   IC      = each signal day, Spearman rank correlation ACROSS COINS between the crash score and the NEXT day's return.
#             crash score = minus the percentile of today's return within that coin's trailing 365 days (today excluded),
#             i.e. the continuous quantity behind H7's 10%-quantile trigger. Needs >= 5 coins with a score that day.
import os
import sys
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
from eda02_costs import FTMOSwapNightly  # noqa: E402
from eda02_strategies import CrashRebound, daily_panel  # noqa: E402

setup()
START, END = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC")
prices = pd.read_parquet("prices_close_stamped.parquet")
volume = pd.read_parquet("volume_close_stamped.parquet")
lo = pd.read_parquet("half_spread_bp_hourly_LOW.parquet")
ALL = list(prices.columns)
UNI = {"all10": ALL, "measured7": [c for c in ALL if c not in ("BNBUSD", "SOLUSD", "BCHUSD")]}

daily, rows = {}, []
for u, cols in UNI.items():
    panel = DataPanel(prices[cols], volume=volume[cols], check_outliers=False)
    cm = CompositeCostModel([RealizedSpread(half_bps=lo[cols]), Commission(bps=3.25), FTMOSwapNightly(prices.index)])
    res = Engine(panel, CrashRebound(k=0), costs=cm).run(start=START, end=END)
    eq = res.equity_curve
    eq_d = eq[eq.index.hour == 0]                                     # equity at each 00:00 UTC
    d = eq_d.pct_change().dropna()
    active = res.positions[cols].abs().sum(axis=1).reindex(d.index - pd.Timedelta("1D")).fillna(0).values > 0
    d_act = d[active]
    daily[u] = d
    m = (1 + d).resample("ME").prod() - 1
    rows.append(dict(universe=u, days=len(d), days_in_position=int(active.sum()),
                     IR_daily=round(d.mean() / d.std(), 4), IR_ann=round(d.mean() / d.std() * np.sqrt(365), 2),
                     IR_daily_active_days=round(d_act.mean() / d_act.std(), 4),
                     mean_return_active_day_bp=round(d_act.mean() * 1e4, 1),
                     hit_rate_active_days=round((d_act > 0).mean(), 3),
                     months=len(m), positive_months=round((m > 0).mean(), 3),
                     best_month_pct=round(100 * m.max(), 1), worst_month_pct=round(100 * m.min(), 1)))
    yr = d.groupby(d.index.year).agg(lambda x: x.mean() / x.std() * np.sqrt(365)).round(2)
    rows[-1].update({f"IR_{y}": v for y, v in yr.items()})
tab = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("IR (Finding Alphas sense) - H7, k=0, LOW cost, TRAIN 2019-01 -> 2023-03-19\n", tab.T.to_string())

# ---- rolling 6-month IR ----
roll = {u: (d.rolling(182, min_periods=150).mean() / d.rolling(182, min_periods=150).std() * np.sqrt(365)) for u, d in daily.items()}
for u, r in roll.items():
    r = r.dropna()
    print(f"\nrolling 6-month IR ({u}): share of windows > 0: {(r > 0).mean():.2f}, > 1: {(r > 1).mean():.2f}, "
          f"min {r.min():.2f}, median {r.median():.2f}, max {r.max():.2f}")

# ---- monthly returns table (all10) ----
m = ((1 + daily["all10"]).resample("ME").prod() - 1) * 100
mt = m.groupby([m.index.year, m.index.month]).first().unstack().round(1)
print("\nmonthly return % (all10), rows = year, columns = month:\n", mt.to_string())

# ---- daily IC (cross-sectional), all 10 coins ----
r = daily_panel(prices)["r"]
pct = pd.DataFrame(index=r.index, columns=r.columns, dtype=float)
for c in r.columns:
    x = r[c].to_numpy()
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        past = x[max(0, i - 365):i]
        past = past[~np.isnan(past)]
        if len(past) >= 180:                                          # same min history as H7's trigger
            out[i] = (past < x[i]).mean()
    pct[c] = out
score = -pct                                                          # bigger = deeper crash vs own history
fwd = r.shift(-1)                                                     # next day's return = the k=0 holding period
ok = score.notna() & fwd.notna()
ic = pd.Series({t: score.loc[t][ok.loc[t]].rank().corr(fwd.loc[t][ok.loc[t]].rank())
                for t in r.index if ok.loc[t].sum() >= 5 and START <= t <= END}).dropna()
ic_on = ic[ic.index.isin(r.index[(score >= -0.10).any(axis=1)])]     # days where at least one coin triggered H7
print(f"\nDAILY IC (Spearman, crash score vs next-day return, across coins): days {len(ic)}, mean {ic.mean():+.4f}, "
      f"std {ic.std():.4f}, IC-IR {ic.mean()/ic.std():+.3f}, t {ic.mean()/ic.std()*np.sqrt(len(ic)):+.2f}, "
      f"share of days > 0: {(ic > 0).mean():.3f}")
print(f"  on H7 trigger days only: days {len(ic_on)}, mean {ic_on.mean():+.4f}, t {ic_on.mean()/ic_on.std()*np.sqrt(len(ic_on)):+.2f}")
print("  mean IC by year:", ic.groupby(ic.index.year).mean().round(4).to_dict())
pd.DataFrame({"ic": ic}).to_csv("cell_05_daily_ic.csv")
tab.to_csv("cell_05_consistency.csv", index=False)

import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
for (u, rr), col in zip(roll.items(), (PAL[0], PAL[1])):
    axes[0].plot(rr.index, rr, color=col, lw=1.3, label=u)
axes[0].axhline(0, color=GRAY, lw=0.8)
axes[0].set_title("rolling 6-month IR (annualised), H7 k=0 LOW cost", loc="left", fontsize=10)
axes[0].legend(frameon=False, fontsize=8)
icr = ic.rolling(120, min_periods=90).mean()
axes[1].plot(icr.index, icr, color=PAL[2], lw=1.3)
axes[1].axhline(0, color=GRAY, lw=0.8)
axes[1].set_title("rolling 120-day mean daily IC (crash score vs next-day return, across coins)", loc="left", fontsize=10)
for ax in axes:
    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color=GRAY, lw=0.6, ls=":")
fig.suptitle("Cell 5 — how consistent is H7? (dotted: Binance -> FTMO prices)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
cellplot(fig, 5, "consistency")
