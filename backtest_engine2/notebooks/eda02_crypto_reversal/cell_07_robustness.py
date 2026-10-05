# Cell 7 — Robustness (Step 5, user 2026-10-04 "c"): decay-first rerun, quintile/concentration, wild-vs-calm per coin
# Stage 6. Diagnostics · Depends on: Cells 1-6. H7 only, k = 0, TRAIN only, all 10 coins (measured7 shown alongside).
# RULES WRITTEN BEFORE RUNNING (2026-10-04):
#  1 DECAY-FIRST - exactly Step 1b RULES.md Gate 2, on per-position GROSS by calendar year (years with >= 20 positions):
#      ALTERNATING (sign changes >= 3) -> flag; DECAY (Spearman(year, effect) <= -0.7 AND 2022 <= 0) -> flag;
#      STRONGEST-RECENT (max year in 2021-2023 AND 2022 > 0) -> survives; else FLAT -> survives.
#  2 CONCENTRATION - FLAG if the best 10% of positions carry more than 100% of total gross (the other 90% lose money),
#      or if gross turns negative after removing the 10 best positions.
#    QUINTILES (all coin-days, not just triggers): next-day return by quintile of today's crash score. Reported, no gate.
#  3 WILD-vs-CALM PER COIN (regime = Cell 6 bucket: BTC 30d vol vs its past median, at the START of the day):
#      HOLDS if wild-regime gross > calm-regime gross in >= 7 of the 10 coins; otherwise FLAG.
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.dirname(ROOT)]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from cellplot import cellplot, setup, PAL, GRAY  # noqa: E402
from eda02_strategies import daily_panel, h7_weights_table  # noqa: E402

setup()
START, END = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC")
prices = pd.read_parquet("prices_close_stamped.parquet")
lo = pd.read_parquet("half_spread_bp_hourly_LOW.parquet")
r = daily_panel(prices)["r"]
fwd = r.shift(-1)                                                   # next day = the k=0 holding period
M7 = [c for c in r.columns if c not in ("BNBUSD", "SOLUSD", "BCHUSD")]

# positions: every H7 trigger (coin, day-end E), gross = next-day return; net LOW = gross - (2 x half at E + 6.5 + 8.22)
W7 = h7_weights_table(r)
ent = W7.stack()
ent = ent[ent > 0]
P = pd.DataFrame({"E": ent.index.get_level_values(0), "coin": ent.index.get_level_values(1)})
P = P[(P.E >= START) & (P.E <= END)]
P["gross_bp"] = [fwd.at[e, c] * 1e4 for e, c in zip(P.E, P.coin)]
P["net_lo_bp"] = P.gross_bp - (2 * np.array([lo.at[e, c] if e in lo.index else np.nan for e, c in zip(P.E, P.coin)])
                               + 6.5 + 1e4 * 0.30 / 365)
P = P.dropna(subset=["gross_bp"])
P["year"] = P.E.dt.year
P["sigma"] = [r.at[e, c] / r[c].loc[:e].iloc[-366:-1].std() for e, c in zip(P.E, P.coin)]   # crash size in own trailing sd

pd.set_option("display.width", 250)


# ---------------- 1. decay-first ----------------
def decay(df, label):
    yr = df.groupby("year").agg(n=("gross_bp", "size"), gross_bp=("gross_bp", "mean"), net_lo_bp=("net_lo_bp", "mean"))
    use = yr[yr.n >= 20]
    eff = use.gross_bp
    signs = np.sign(eff.to_numpy())
    flips = int((np.diff(signs) != 0).sum())
    rho = spearmanr(eff.index, eff.to_numpy()).statistic if len(eff) >= 3 else np.nan
    e22 = eff.get(2022, np.nan)
    if flips >= 3:
        verdict = "ALTERNATING -> FLAG"
    elif rho <= -0.7 and e22 <= 0:
        verdict = "DECAY -> FLAG"
    elif eff.idxmax() in (2021, 2022, 2023) and e22 > 0:
        verdict = "STRONGEST-RECENT -> survives"
    else:
        verdict = "FLAT -> survives"
    print(f"\n1. DECAY-FIRST ({label}): sign changes {flips}, Spearman(year, gross) {rho:+.2f}, 2022 gross {e22:+.1f} bp "
          f"-> {verdict}\n{yr.round(1).to_string()}")
    return yr, verdict


yr_all, v_all = decay(P, "all 10")
yr_m7, v_m7 = decay(P[P.coin.isin(M7)], "measured 7")

# ---------------- 2. concentration + quintiles ----------------
g = P.gross_bp.sort_values(ascending=False)
top10 = g.iloc[: int(np.ceil(0.10 * len(g)))].sum() / g.sum()
wo10 = g.iloc[10:].mean()
flag2 = (top10 > 1.0) or (wo10 < 0)
print(f"\n2. CONCENTRATION (all 10, {len(g)} positions): best 10% carry {100*top10:.0f}% of total gross; "
      f"mean gross without the 10 best = {wo10:+.1f} bp (with them {g.mean():+.1f}) -> {'FLAG' if flag2 else 'ok'}")
P["sev_q"] = pd.qcut(P.sigma, 5, labels=["Q1 deepest", "Q2", "Q3", "Q4", "Q5 mildest"])   # sigma < 0: lowest = deepest
sev = P.groupby("sev_q").agg(positions=("gross_bp", "size"), sigma_median=("sigma", "median"), gross_bp=("gross_bp", "mean"),
                             t=("gross_bp", lambda x: x.mean() / x.std() * np.sqrt(len(x))), net_lo_bp=("net_lo_bp", "mean"),
                             share_of_gross=("gross_bp", lambda x: x.sum() / P.gross_bp.sum()))
print("   among H7 triggers, by crash size (today's return in units of the coin's trailing-365d sd):\n", sev.round(2).to_string())

pct = pd.DataFrame(index=r.index, columns=r.columns, dtype=float)       # trailing-365d percentile of today's return
for c in r.columns:
    x = r[c].to_numpy()
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        past = x[max(0, i - 365):i]
        past = past[~np.isnan(past)]
        if len(past) >= 180:
            out[i] = (past < x[i]).mean()
    pct[c] = out
Q = pd.DataFrame({"pct": pct.stack(), "fwd": fwd.stack()}).dropna()
Q = Q[(Q.index.get_level_values(0) >= START) & (Q.index.get_level_values(0) <= END)]
Q["q"] = pd.cut(Q.pct, [-0.01, 0.10, 0.2, 0.4, 0.6, 0.8, 1.0],
                labels=["<10% (H7 zone)", "10-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
qq = Q.groupby("q").fwd.agg(coin_days="size", next_day_bp=lambda x: 1e4 * x.mean(),
                            t=lambda x: x.mean() / x.std() * np.sqrt(len(x)))
print("\n   ALL coin-days: next-day return by where today's return sits in the coin's own last-365d range:\n", qq.round(2).to_string())

# ---------------- 3. wild vs calm, per coin ----------------
btc = prices["BTCUSD"][prices.index.hour == 0].dropna()
vol = np.log(btc).diff().rolling(30, min_periods=25).std() * np.sqrt(365)
cut = vol.expanding(90).median().shift(1)
wild = (vol > cut).reindex(r.index)
P["wild"] = wild.reindex(P.E).to_numpy()
pc = P.dropna(subset=["wild"]).groupby(["coin", "wild"]).gross_bp.agg(["size", "mean"]).unstack()
pc.columns = [f"{a}_{'wild' if b else 'calm'}" for a, b in pc.columns]
pc["wild_minus_calm"] = pc["mean_wild"] - pc["mean_calm"]
n_hold = int((pc.wild_minus_calm > 0).sum())
print(f"\n3. WILD vs CALM PER COIN (gross bp per position): wild > calm in {n_hold} of {len(pc)} coins -> "
      f"{'HOLDS' if n_hold >= 7 else 'FLAG'}\n{pc.round(1).to_string()}")

pd.DataFrame({"check": ["decay all10", "decay measured7", "concentration", "wild>calm per coin"],
              "result": [v_all, v_m7, "FLAG" if flag2 else "ok", f"{n_hold}/{len(pc)} " + ("HOLDS" if n_hold >= 7 else "FLAG")]}
             ).to_csv("cell_07_robustness.csv", index=False)

import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].bar(yr_all.index.astype(str), yr_all.gross_bp, color=PAL[0])
axes[0].axhline(0, color=GRAY, lw=0.8)
axes[0].set_title(f"1. gross bp/position by year\n{v_all}", loc="left", fontsize=9)
axes[1].bar(range(len(qq)), qq.next_day_bp, color=[PAL[5]] + [PAL[0]] * (len(qq) - 1))
axes[1].set_xticks(range(len(qq)))
axes[1].set_xticklabels(qq.index, rotation=30, fontsize=7)
axes[1].axhline(0, color=GRAY, lw=0.8)
axes[1].set_title("2. next-day bp by today's percentile\n(all coin-days)", loc="left", fontsize=9)
x = np.arange(len(pc))
axes[2].bar(x - 0.2, pc.mean_wild, 0.38, color=PAL[2], label="wild")
axes[2].bar(x + 0.2, pc.mean_calm, 0.38, color=PAL[1], label="calm")
axes[2].set_xticks(x)
axes[2].set_xticklabels([c[:-3] for c in pc.index], rotation=45, fontsize=7)
axes[2].axhline(0, color=GRAY, lw=0.8)
axes[2].legend(frameon=False, fontsize=7)
axes[2].set_title(f"3. gross bp/position, wild vs calm\nwild > calm in {n_hold}/{len(pc)} coins", loc="left", fontsize=9)
fig.suptitle("Cell 7 — H7 robustness, TRAIN, k = 0", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
cellplot(fig, 7, "robustness")
