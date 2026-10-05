# Cell 8 — Step 4 (one lever): H7 + pre-registered volatility filter, TRAIN (in-sample) then VAL (opened ONCE)
# Stage 7. Validation · Depends on: Cells 1-7 · Pre-registration: finding-alphas hunts/.../step4/PREREG_vol_filter.md
# User 2026-10-04: open VAL once (1a); pass condition (2a): primary = filtered H7, k=0, LOW, all 10, VAL;
#   INCONCLUSIVE if < 30 positions; else PASS iff mean gross > 0 AND mean net(LOW) > 0 per position; else FAIL.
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
from backtest.metrics.core import sharpe_ratio  # noqa: E402
from eda02_costs import FTMOSwapNightly, rollover_stamps  # noqa: E402
from eda02_strategies import (CrashRebound, CrashReboundVolFilter, btc_wild, daily_panel,  # noqa: E402
                              h7_vf_weights_table)

setup()
DATA = os.path.join(ROOT, "data", "eda02_crypto")
TRAIN = (pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC"))
VAL = (pd.Timestamp("2023-03-25", tz="UTC"), pd.Timestamp("2023-11-30 23:00", tz="UTC"))
CUT = pd.Timestamp("2023-11-30 23:59:59", tz="UTC")
COINS = ["BTCUSD", "ETHUSD", "BNBUSD", "SOLUSD", "XRPUSD", "DOGEUSD", "ADAUSD", "LTCUSD", "BCHUSD", "DOTUSD"]
TICK = ["BTCUSD", "ETHUSD", "XRPUSD", "LTCUSD", "ADAUSD", "DOGEUSD", "DOTUSD"]
M7 = [c for c in COINS if c not in ("BNBUSD", "SOLUSD", "BCHUSD")]

# ---- extended panel through VAL end: same construction as Cell 1 ----
close, qvol = {}, {}
for c in COINS:
    df = pd.read_parquet(os.path.join(DATA, "validated", f"validated_{c}.parquet"))
    df["t_close"] = df["t"] + pd.Timedelta("1h")
    df = df[df["t_close"] <= CUT].set_index("t_close").sort_index()
    sw = df["source"].ne(df["source"].shift()) & df["source"].shift().notna()
    df = df.drop(df.index[sw.shift(-1, fill_value=False)])
    close[c] = df["price"]
    raw = pd.read_parquet(os.path.join(DATA, f"binance_{c}.parquet"), columns=["t", "quote_vol"])
    qvol[c] = raw.set_index(raw["t"] + pd.Timedelta("1h"))["quote_vol"]
prices = pd.DataFrame(close)
volume = pd.DataFrame(qvol).reindex(prices.index)
assert prices.index.max() <= CUT
train_px = pd.read_parquet("prices_close_stamped.parquet")
same = prices.loc[train_px.index, train_px.columns]
assert np.allclose(same.fillna(-1).values, train_px.fillna(-1).values), "extended panel differs from Cell 1 on TRAIN"

# ---- spreads: TRAIN = Cell 3 frames; VAL = FTMO quote at t (tick coins) else TRAIN coin x hour statistic ----
lo3 = pd.read_parquet("half_spread_bp_hourly_LOW.parquet")
hi3 = pd.read_parquet("half_spread_bp_hourly_HIGH.parquet")
recent = lo3[lo3.index >= pd.Timestamp("2022-02-01", tz="UTC")]
med_h = recent.groupby(recent.index.hour).median()
p90_h = hi3[hi3.index >= pd.Timestamp("2022-02-01", tz="UTC")].groupby(hi3[hi3.index >= pd.Timestamp("2022-02-01", tz="UTC")].index.hour).median()
idx = prices.index
half_lo = lo3.reindex(idx)
half_hi = hi3.reindex(idx)
v = idx > TRAIN[1]
hrs = idx[v].hour
for c in COINS:
    half_lo.loc[v, c] = med_h[c].reindex(range(24)).ffill().bfill().to_numpy()[hrs]
    half_hi.loc[v, c] = p90_h[c].reindex(range(24)).ffill().bfill().to_numpy()[hrs]
measured_val = 0
for c in TICK:
    q = pd.read_parquet(os.path.join(DATA, "ftmo", "trade_minute_val", f"{c}.parquet")).set_index("t")["half_bp"].dropna()
    q = q[q.index.isin(idx)]
    half_lo.loc[q.index, c] = q.values
    half_hi.loc[q.index, c] = np.maximum(q.values, half_hi.loc[q.index, c].values)
    measured_val += len(q)
print(f"VAL spreads: {measured_val} trade minutes charged the MEASURED FTMO quote (7 tick coins); "
      "BNB/SOL = TRAIN stand-in; others/hours = TRAIN 2022-23 coin x hour statistic")

# ---- truncation test for the filtered strategy (TRAIN + VAL days) ----
r = daily_panel(prices)["r"]
wild = btc_wild(prices)
WF = h7_vf_weights_table(r, wild)
panel_all = DataPanel(prices, volume=volume, check_outliers=False)
rng = np.random.default_rng(84)
days = WF.index[WF.index >= TRAIN[0]]
on = WF.index[(WF.abs().sum(axis=1) > 0) & (WF.index >= TRAIN[0])]
pick = pd.DatetimeIndex(sorted(set(rng.choice(days, 120, replace=False)) | set(rng.choice(on, min(80, len(on)), replace=False))))
s = CrashReboundVolFilter(k=0)
fails = sum(not np.allclose(s.generate_weights(panel_all.as_of(t), t).reindex(WF.columns).fillna(0).values,
                            WF.loc[t].values, atol=1e-12) for t in pick)
print(f"TRUNCATION TEST (filtered H7): {len(pick)} days, {fails} mismatches")
assert fails == 0
print(f"filter ON share of days: TRAIN {wild[(wild.index >= TRAIN[0]) & (wild.index <= TRAIN[1])].mean():.2f}, "
      f"VAL {wild[(wild.index >= VAL[0]) & (wild.index <= VAL[1])].mean():.2f}")


# ---- runs ----
def positions_table(res, cols, k):
    rows = []
    for t in res.positions.index[res.positions.index.hour == k]:
        held = res.positions.loc[t, cols]
        for c in cols:
            if held[c] == 0:
                continue
            t2 = t + pd.Timedelta("24h")
            pe, px = prices.at[t, c], prices[c].get(t2, np.nan)
            nights = float(rollover_stamps(idx[(idx > t) & (idx <= t2)]).sum())
            g = np.sign(held[c]) * (px / pe - 1) * 1e4
            cost = lambda h: h.at[t, c] + (h.at[t2, c] if t2 in h.index else h.at[t, c]) + 6.5 + nights * 1e4 * 0.30 / 365
            rows.append(dict(t=t, coin=c, gross=g, net_lo=g - cost(half_lo), net_hi=g - cost(half_hi)))
    return pd.DataFrame(rows)


runs = []
t0 = time.time()
for per, (a, b) in (("TRAIN", TRAIN), ("VAL", VAL)):
    for uni, cols in (("all10", COINS), ("measured7", M7)):
        panel = DataPanel(prices[cols], volume=volume[cols], check_outliers=False)
        for filt in ((True,) if per == "TRAIN" else (False, True)):
            for k in (0, 1):
                S = CrashReboundVolFilter if filt else CrashRebound
                for lvl in ("LOW", "HIGH"):
                    cm = CompositeCostModel([RealizedSpread(half_bps=(half_lo if lvl == "LOW" else half_hi)[cols]),
                                             Commission(bps=3.25), FTMOSwapNightly(idx)])
                    res = Engine(panel, S(k=k), costs=cm).run(start=a, end=b)
                    rr = res.returns.dropna()
                    eq = res.equity_curve
                    P = positions_table(res, cols, k) if lvl == "LOW" else P
                    n = len(P)
                    runs.append(dict(period=per, universe=uni, filtered=filt, k=k, cost=lvl, positions=n,
                                     gross_bp=round(P.gross.mean(), 1) if n else np.nan,
                                     t_gross=round(P.gross.mean() / P.gross.std() * np.sqrt(n), 2) if n > 1 else np.nan,
                                     net_bp=round((P.net_lo if lvl == "LOW" else P.net_hi).mean(), 1) if n else np.nan,
                                     hit=round(((P.net_lo if lvl == "LOW" else P.net_hi) > 0).mean(), 2) if n else np.nan,
                                     sharpe=round(sharpe_ratio(rr, ann_factor=8760), 2),
                                     total_ret_pct=round(100 * (eq.iloc[-1] / eq.iloc[0] - 1), 1),
                                     max_dd_pct=round(100 * (eq / eq.cummax() - 1).min(), 1)))
                    if per == "VAL" and filt and uni == "all10" and k == 0 and lvl == "LOW":
                        primary, primary_P = runs[-1], P.copy()
    print(f"  {per} done ({time.time() - t0:.0f}s)", flush=True)

tab = pd.DataFrame(runs)
tab.to_csv("cell_08_volfilter_val.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print("\nRESULTS (gross/net = mean bp per position; Sharpe on hourly returns x sqrt(8760))\n", tab.to_string(index=False))

n, g, nl = primary["positions"], primary["gross_bp"], primary["net_bp"]
verdict = "INCONCLUSIVE (< 30 positions)" if n < 30 else ("PASS" if (g > 0 and nl > 0) else "FAIL")
print(f"\nPRE-REGISTERED TEST (filtered H7, k=0, LOW, all 10, VAL): positions {n}, gross {g:+.1f} bp, net {nl:+.1f} bp "
      f"-> {verdict}")
if len(primary_P):
    print("VAL positions of the primary cell by month:\n",
          primary_P.groupby(primary_P.t.dt.to_period("M")).agg(positions=("gross", "size"), gross=("gross", "mean"),
                                                               net_lo=("net_lo", "mean")).round(1).to_string())
pd.DataFrame([{"test": "PREREG_vol_filter", "positions": n, "gross_bp": g, "net_lo_bp": nl, "verdict": verdict}]).to_csv(
    "cell_08_prereg_result.csv", index=False)

import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(11, 3.6))
b = prices["BTCUSD"][prices.index.hour == 0]
vol = np.log(b).diff().rolling(30, min_periods=25).std() * np.sqrt(365)
ax.plot(vol.index, vol, color=PAL[0], lw=1.1, label="BTC 30d vol")
ax.plot(vol.index, vol.expanding(90).median().shift(1), color=PAL[5], lw=1.1, ls="--", label="past-median cut-off")
ax.axvspan(VAL[0], VAL[1], color=GRAY, alpha=0.15, label="VAL")
ax.legend(frameon=False, fontsize=8)
ax.set_title(f"Cell 8 — filter state; pre-registered VAL test: {verdict}", loc="left", fontsize=10)
cellplot(fig, 8, "volfilter")
