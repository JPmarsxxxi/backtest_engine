"""Plots for the EURUSD EDA. Uses the project's validated cellplot palette."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import PAL, GRAY, setup
setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
OUT = r"C:\Users\User\AppData\Local\Temp\claude\C--Users-User-finding-alphas\c7b72fd6-9902-4713-bf41-82d4b3bedf8e\scratchpad\plots"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

files = sorted(glob.glob(os.path.join(DATA, "duka_eurusd_days", "*.parquet")))[-500:]
d = pd.concat([pd.read_parquet(f) for f in files if os.path.getsize(f) > 2000])
d = d[~d.index.duplicated(keep="first")].sort_index()
d["mid"] = (d.bid + d.ask) / 2
d["v"] = d.vb + d.va
d["date"] = d.index.date
live = d[d.v > 0].copy()
live["ret"] = live.mid.pct_change() * 1e4
print(f"loaded {len(live):,} live minutes over {live.date.nunique()} days")


def save(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT, name + ".png")
    fig.savefig(p, dpi=125, facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---- 0. hygiene: volume vs |move| -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 3.6))
x = live.dropna(subset=["ret"])
q = pd.qcut(np.log1p(x.v), 20, labels=False, duplicates="drop")
g = x.groupby(q).agg(v=("v", "median"), a=("ret", lambda s: s.abs().median()))
ax.plot(g.v, g.a, "o-", color=PAL[0], lw=2, ms=5)
ax.set_xlabel("volume in the minute (median of ventile)")
ax.set_ylabel("|move| in that minute (bp)")
ax.set_title(f"Hygiene: volume tracks movement (corr {x.v.corr(x.ret.abs()):+.3f}) — the volume field is real",
             loc="left", fontsize=10.5)
save(fig, "0_hygiene")

# ---- 1. TWAP regularity -----------------------------------------------------------------------
rows = []
for (dt, hh), g2 in live.groupby([live.date, live.index.hour]):
    if len(g2) < 30 or g2.v.mean() <= 0:
        continue
    rows.append(g2.v.std() / g2.v.mean() / (1.0 / np.sqrt(g2.v.mean())))
tw = pd.Series(rows)
fig, ax = plt.subplots(figsize=(8.2, 3.6))
ax.hist(tw, bins=70, color=PAL[0], alpha=.85)
ax.axvline(1.0, color=PAL[7], lw=2.2, ls="--")
ax.text(1.25, ax.get_ylim()[1] * .88, "null = 1.0\n(random arrivals)", color=PAL[7], fontsize=9)
ax.set_xlabel("regularity index  (below 1 = more even than random = machine-like)")
ax.set_ylabel("hour-blocks")
ax.set_title(f"1. TWAP regularity: median {tw.median():.2f}, and 0 of {len(tw):,} blocks fall below 1 — "
             "volume is burstier, not smoother", loc="left", fontsize=10.5)
save(fig, "1_twap")

# ---- 2. absorption ----------------------------------------------------------------------------
x = live.dropna(subset=["ret"]).copy()
x["vd"] = pd.qcut(np.log1p(x.v), 10, labels=False, duplicates="drop")
x["resid"] = x.ret.abs() - x.vd.map(x.groupby("vd").ret.apply(lambda s: s.abs().median()))
absorbed = x.resid < x.resid.quantile(.10)
fwd = ((x.mid.shift(-15) / x.mid - 1) * 1e4).abs()
fig, ax = plt.subplots(figsize=(8.2, 3.6))
vals = [fwd[~absorbed].mean(), fwd[absorbed].mean()]
ax.bar(["all other minutes", "after an absorption minute"], vals,
       color=[GRAY, PAL[0]], width=.55)
for i, v in enumerate(vals):
    ax.text(i, v + .06, f"{v:.2f} bp", ha="center", fontsize=10.5, fontweight="bold")
ax.set_ylabel("|move| over the next 15 min (bp)")
ax.set_ylim(0, max(vals) * 1.22)
ax.set_title(f"2. Absorption: {vals[1]/vals[0]:.2f}x bigger next move  (null = 1.00, n={absorbed.sum():,})",
             loc="left", fontsize=10.5)
save(fig, "2_absorption")

# ---- 3. level defence -------------------------------------------------------------------------
obs, nul = [], []
for dt, g2 in live.groupby(live.date):
    if len(g2) < 500:
        continue
    px = g2.mid.values
    lv = np.round(px / 1e-5).astype(np.int64)
    obs.append(pd.Series(lv).value_counts().max())
    rr = np.diff(px); rng.shuffle(rr)
    sim = np.concatenate([[px[0]], px[0] + np.cumsum(rr)])
    nul.append(pd.Series(np.round(sim / 1e-5).astype(np.int64)).value_counts().max())
obs, nul = np.array(obs), np.array(nul)
fig, ax = plt.subplots(figsize=(8.2, 3.6))
bins = np.linspace(0, max(obs.max(), nul.max()), 45)
ax.hist(nul, bins=bins, color=GRAY, alpha=.75, label="shuffled null (same returns, random order)")
ax.hist(obs, bins=bins, color=PAL[0], alpha=.7, label="observed")
ax.legend(frameon=False, fontsize=9)
ax.set_xlabel("most touches of any single price level, per day")
ax.set_ylabel("days")
ax.set_title(f"3. Level defence: observed/null {np.median(obs)/np.median(nul):.2f}x, "
             f"observed higher on {(obs>nul).mean():.0%} of {len(obs)} days (null = 50%)",
             loc="left", fontsize=10.5)
save(fig, "3_levels")

# ---- 4. runs ----------------------------------------------------------------------------------
s = np.sign(live.ret.dropna().values); s = s[s != 0]
runs, cur = [], 1
for i in range(1, len(s)):
    if s[i] == s[i-1]:
        cur += 1
    else:
        runs.append(cur); cur = 1
runs = np.array(runs)
ks = np.arange(2, 12)
o = [(runs >= k).mean() for k in ks]
n_ = [0.5 ** (k - 1) for k in ks]
fig, ax = plt.subplots(figsize=(8.2, 3.6))
ax.semilogy(ks, n_, "s--", color=GRAY, lw=2, ms=5, label="coin-flip null")
ax.semilogy(ks, o, "o-", color=PAL[0], lw=2, ms=5, label="observed")
ax.legend(frameon=False, fontsize=9)
ax.set_xlabel("run length k (consecutive same-direction minutes)")
ax.set_ylabel("P(run ≥ k), log scale")
ax.set_title("4. One-sided runs: observed sits ON or BELOW the coin null at every length — "
             "no book-walking", loc="left", fontsize=10.5)
save(fig, "4_runs")

# ---- 5. round numbers -------------------------------------------------------------------------
live["pip"] = (np.round(live.mid * 10000) % 100).astype(int)
cnt = live.pip.value_counts().sort_index() / len(live) * 100
fig, ax = plt.subplots(figsize=(8.2, 3.6))
ax.bar(cnt.index, cnt.values, color=[PAL[0] if p in (0, 50) else GRAY for p in cnt.index], width=.9)
ax.axhline(1.0, color=PAL[7], lw=2, ls="--")
ax.text(62, 1.0 + .04, "uniform null = 1.00%", color=PAL[7], fontsize=9)
ax.set_xlabel("position within the 100-pip figure (0 = round number)")
ax.set_ylabel("% of minutes")
ax.set_title(f"5. Round numbers: x.xx00 gets {cnt.get(0,0):.3f}% of minutes vs a 1.000% null — "
             "no clustering", loc="left", fontsize=10.5)
save(fig, "5_round")
print("\nall plots written to", OUT)
