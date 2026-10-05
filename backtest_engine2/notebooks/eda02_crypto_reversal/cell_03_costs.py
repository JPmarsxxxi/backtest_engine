# Cell 3 — Costs: FTMO spread AT THE TRADE MINUTE, commission, nightly FTMO swap (Friday x3)
# Stage 4. Costs · skills/04-costs.md §4, §4b · Depends on: Cell 1
# Decisions (user, 2026-10-04) - replace the 2026-09-30 Binance-quote spread:
#   1a  spread = FTMO's OWN bid/ask at the trade minute (data-hygiene rule 3), from FTMO ticks (finding-alphas p16):
#       measured at t where sampled (2022-02 -> TRAIN end, k in {0,1,2,4} UTC); elsewhere (2019-21) the coin's
#       median (LOW) / p90 (HIGH) at that hour over the tick sample, applied backwards - a COST ASSUMPTION, flagged
#   2a  BNB, BCH (FTMO ticks only from 2025 = sealed): FTMO H1 bar spread by hour 2022 -> TRAIN end, marked UNVERIFIED
#       (bar spread = the hour's minimum)
#   BNB, SOL (user 1a 2a): STAND-IN = median across the 7 tick-measured coins (BNB bars read 0.17 bp - likely scale error;
#       SOL's only figure is a 2026 new-pricing snapshot)
#   default taken, flagged: commission 3.25 bp/side kept although
#   FTMO added it with tighter spreads on 2025-07-28 (old spreads + new commission = conservative)
# Swap: discrete, once per night at FTMO server midnight (17:00 New York), Fri x3, weekend 0.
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
from eda02_costs import FTMOSwapNightly, ftmo_trade_minute_half_frames, rollover_stamps  # noqa: E402
from eda02_strategies import daily_panel, h7_weights_table  # noqa: E402

setup()
FDIR = os.path.join(ROOT, "data", "eda02_crypto", "ftmo")
CUTOFF = pd.Timestamp("2023-03-19 23:59:59", tz="UTC")
TICK_COINS = ["BTCUSD", "ETHUSD", "XRPUSD", "LTCUSD", "ADAUSD", "DOGEUSD", "DOTUSD"]
BAR_COINS = ["BNBUSD", "BCHUSD"]
prices = pd.read_parquet("prices_close_stamped.parquet")
COINS = list(prices.columns)
snap = (pd.read_csv("ftmo_costs.csv", index_col=0)["spread_rt_bp"] / 2.0)

tick = {}
for c in TICK_COINS:
    d = pd.read_parquet(os.path.join(FDIR, "trade_minute", f"{c}.parquet"))
    assert (d["quote_age_s"].dropna() >= 0).all(), "a quote stamped AFTER the trade minute"
    d = d[d["t"] <= CUTOFF]
    tick[c] = d.set_index("t")["half_bp"]
bars = {}
for c in BAR_COINS:
    b = pd.read_parquet(os.path.join(FDIR, f"ftmo_h1_{c}.parquet"), columns=["t", "spread_bp", "zero_spread"])
    b = b[(b["t"] >= pd.Timestamp("2022-01-01", tz="UTC")) & (b["t"] <= CUTOFF) & ~b["zero_spread"]]
    bars[c] = b.set_index("t")["spread_bp"]                 # indexed by bar OPEN: the hour that starts at the trade stamp

half_lo, half_hi, kind = ftmo_trade_minute_half_frames(prices.index, tick, bars, {"SOLUSD": snap["SOLUSD"]})
half_lo, half_hi, kind = half_lo[COINS], half_hi[COINS], kind[COINS]

# BNB, SOL stand-in (user 2026-10-04: 1a, 2a): BNB's FTMO bar spread read 0.17 bp half (12x tighter than BTC - likely a
# scale error, uncheckable: BNB ticks start 2025 = sealed); SOL's only figure is a 2026 snapshot from FTMO's NEW pricing.
# Both are charged the MEDIAN ACROSS THE 7 TICK-MEASURED COINS of their per-hour median (LOW) / p90 (HIGH)   [STAND-IN]
STANDIN = ["BNBUSD", "SOLUSD"]
per_coin_med = pd.DataFrame({c: s.dropna().groupby(s.dropna().index.hour).median() for c, s in tick.items()})
per_coin_p90 = pd.DataFrame({c: s.dropna().groupby(s.dropna().index.hour).quantile(0.9) for c, s in tick.items()})
st_lo = per_coin_med.median(axis=1).reindex(range(24))
st_hi = per_coin_p90.median(axis=1).reindex(range(24))
st_lo, st_hi = st_lo.fillna(st_lo.max()), st_hi.fillna(st_hi.max())
for c in STANDIN:
    half_lo[c] = st_lo.to_numpy()[prices.index.hour]
    half_hi[c] = st_hi.to_numpy()[prices.index.hour]
    kind[c] = "standin-median-7"

# ---- look-ahead test: where a measured quote is charged, it is THE quote in force at t (age >= 0 checked above) ----
rng = np.random.default_rng(7)
fails = 0
for c in TICK_COINS:
    m = tick[c].dropna()
    for t in rng.choice(m.index, 30, replace=False):
        fails += int(not np.isclose(half_lo.loc[t, c], m.loc[t]))
print(f"SPREAD CHECK: 7 coins x 30 sampled trade minutes, LOW == quote in force at t: {fails} mismatches")
assert fails == 0

half_lo.to_parquet("half_spread_bp_hourly_LOW.parquet")
half_hi.to_parquet("half_spread_bp_hourly_HIGH.parquet")

swap = FTMOSwapNightly(prices.index)
costs_lo = CompositeCostModel([RealizedSpread(half_bps=half_lo), Commission(bps=3.25), swap])
costs_hi = CompositeCostModel([RealizedSpread(half_bps=half_hi), Commission(bps=3.25), swap])

# ---- checks ----
roll = rollover_stamps(prices.index)
wk = roll.groupby(roll.index.tz_convert("America/New_York").dayofweek).agg(["count", "first"])
print("rollover bars by New-York weekday (0=Mon): count, multiplier\n", wk.rename(columns={"first": "mult"}).T.to_string())

listed = prices.notna()
at = {k: prices.index.hour == k for k in (0, 1, 2, 4)}
W7 = h7_weights_table(daily_panel(prices)["r"])
h7_bar = W7.reindex(prices.index).fillna(0) > 0            # the 00:00 bars where H7 enters (k = 0)
meas = kind.eq("measured-at-t")
tbl = pd.DataFrame(index=COINS)
tbl["source"] = [("ticks" if c in TICK_COINS else "STAND-IN median of 7" if c in STANDIN else "bars-UNVERIFIED")
                 for c in COINS]
tbl["measured_minutes"] = (meas & listed).sum()
for k in (0, 1, 2, 4):
    tbl[f"LOW_half_k{k}"] = half_lo.where(listed)[at[k]].median().round(3)
tbl["HIGH_half_k0"] = half_hi.where(listed)[at[0]].median().round(3)
tbl["measured_half_on_H7_entries"] = half_lo.where(h7_bar & meas).median().round(3)
tbl["measured_half_all_k0"] = half_lo.where(meas & listed)[at[0]].median().round(3)
swap_night = 1e4 * 0.30 / 365
tbl["rt_24h_LOW_bp"] = (2 * tbl["LOW_half_k0"] + 6.5 + swap_night).round(2)
tbl["rt_24h_HIGH_bp"] = (2 * tbl["HIGH_half_k0"] + 6.5 + swap_night).round(2)
pd.set_option("display.width", 250)
print("\nFTMO half-spreads in bp at the trade minute (TRAIN 2019 -> 2023-03-19, listed bars). Round trip 24h = "
      "2 x half + 6.50 commission + 8.22 one swap night\n", tbl.to_string())
tbl.to_csv("cell_03_cost_table.csv")
print("\nshare of k=0 bars charged a MEASURED quote, by year:\n",
      (meas & listed)[at[0]].groupby(prices.index[at[0]].year).sum().div(listed[at[0]].groupby(prices.index[at[0]].year).sum())
      .round(2).to_string())

panel = DataPanel(prices, check_outliers=False)
t_tue = roll.index[(roll.index.tz_convert("America/New_York").dayofweek == 1) & (roll.index.year == 2022)][10]
t_fri = roll.index[(roll.index.tz_convert("America/New_York").dayofweek == 4) & (roll.index.year == 2022)][10]
t0 = tick["DOGEUSD"].dropna().index[100]
trade = pd.Series(0.0, index=COINS)
trade["DOGEUSD"] = 1.0
e_lo = costs_lo.trade_cost(trade, panel.as_of(t0)) * 1e4
e_hi = costs_hi.trade_cost(trade, panel.as_of(t0)) * 1e4
print(f"\nengine hand check, DOGE 1.0x at {t0}: entry LOW {e_lo:.3f} bp (expect {tick['DOGEUSD'][t0]:.3f}+3.25), "
      f"HIGH {e_hi:.3f} bp (expect {half_hi.loc[t0, 'DOGEUSD']:.3f}+3.25); "
      f"swap Tue {costs_lo.holding_cost(trade, panel.as_of(t_tue))*1e4:.2f} bp (8.22), "
      f"Fri {costs_lo.holding_cost(trade, panel.as_of(t_fri))*1e4:.2f} bp (24.66)")

import matplotlib.pyplot as plt  # noqa: E402
k0 = prices.index[at[0]]
fig, axes = plt.subplots(2, 5, figsize=(14, 5.2), sharex=True)
for ax, c in zip(axes.ravel(), COINS):
    lo = half_lo.loc[k0, c].where(listed.loc[k0, c]).resample("MS").median()
    hi = half_hi.loc[k0, c].where(listed.loc[k0, c]).resample("MS").median()
    ax.plot(hi.index, hi, color=PAL[5], lw=1.2, label="HIGH")
    ax.plot(lo.index, lo, color=PAL[0], lw=1.4, label="LOW")
    ax.axvline(pd.Timestamp("2022-02-01", tz="UTC"), color=GRAY, lw=0.6, ls=":")
    ax.set_title(f"{c} ({tbl.loc[c, 'source']})", fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Cell 3 — FTMO half-spread charged at the 00:00 UTC trade minute, bp (monthly median); right of dotted line = "
             "measured quote at t, left = 2022-23 statistic applied backwards", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 3, "spread_charged")
