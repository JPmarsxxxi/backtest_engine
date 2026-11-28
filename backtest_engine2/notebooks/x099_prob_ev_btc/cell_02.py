# Cell 2 — EDA: the event x horizon probability table, TRAIN only.
# Sub-claim: "The probabilities of the events we'd bet on are estimable across horizons, and the
#             cost band's bite varies enough with horizon to change which events are tradeable."
# Decision rule (pre-committed): SUPPORTED if >=1 horizon has cost/median|move| < 25% AND n >= 500;
#   REFUTED if every horizon's cost exceeds 50% of a median move; INCONCLUSIVE in between.
# Cost model: spread 0.129 + commission 6.50 = 6.63 bp always, + 8.22 bp per DAILY ROLLOVER CROSSED.
#   Rollover pinned to 22:00 UTC (FTMO server 00:00 EET). KNOWN APPROXIMATION: under EEST the true
#   rollover is 21:00 UTC, so summer windows can be off by one hour at the boundary.
import os, sys, glob
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup  # noqa: E402
setup()
import matplotlib.pyplot as plt  # noqa: E402

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
TRAIN = ("2017-08-18", "2023-03-19")          # SPLITS.md
FIXED_BP, SWAP_BP = 0.129135 + 6.50, 8.22
HORIZONS = [("1h", "1h"), ("4h", "4h"), ("6h", "6h"), ("12h", "12h"),
            ("24h", "24h"), ("3d", "3D"), ("5d", "5D"), ("20d", "20D")]

# ---- load TRAIN 1m closes ---------------------------------------------------------------------
files = [f for f in sorted(glob.glob(os.path.join(DATA, "binance_btcusdt_1m", "*.parquet")))
         if TRAIN[0] <= os.path.basename(f)[:10] <= TRAIN[1]]
m1 = pd.concat([pd.read_parquet(f, columns=["close"]) for f in files]).sort_index()
m1 = m1[~m1.index.duplicated(keep="last")]
print(f"TRAIN 1m closes: {len(m1):,} bars  {m1.index.min()} -> {m1.index.max()}")

rolls = pd.date_range(m1.index.min().normalize(), m1.index.max().normalize() + pd.Timedelta(days=1),
                      freq="D", tz="UTC") + pd.Timedelta(hours=22)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2*n)) / d
    h = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / d
    return 100*(c-h), 100*(c+h)


rows, detail = [], {}
print("[stage] loop start", flush=True)
for label, rule in HORIZONS:
    print(f"  [h] {label} ...", flush=True)
    s = m1["close"].resample(rule).last().dropna()
    r = s.pct_change().dropna()
    t1 = r.index
    t0 = s.index[:-1]
    # rollovers strictly inside each bar's window (t0, t1]
    n_roll = np.searchsorted(rolls, t1, "right") - np.searchsorted(rolls, t0, "right")
    cost = (FIXED_BP + SWAP_BP * n_roll) / 1e4
    rbp = r.values * 1e4
    med = np.median(np.abs(rbp))
    up, dn = rbp > cost*1e4, rbp < -cost*1e4
    stall = ~up & ~dn
    big1, big2 = np.abs(rbp) > med, np.abs(rbp) > 2*med
    prev = np.sign(np.r_[np.nan, rbp[:-1]])
    cont_mask = ~np.isnan(prev) & (np.sign(rbp) != 0)
    cont = (np.sign(rbp)[cont_mask] == prev[cont_mask])
    n = len(rbp)
    ev = {"up-net": up, "down-net": dn, "stall": stall, "|move|>1x": big1, "|move|>2x": big2}
    d = {"horizon": label, "n": n, "cost_bp": cost.mean()*1e4, "roll/bar": n_roll.mean(),
         "med|move|_bp": med, "cost/med": cost.mean()*1e4/med}
    for k_, v in ev.items():
        d[k_] = 100*v.mean()
    d["continuation"] = 100*cont.mean()
    d["mean_bp"] = rbp.mean()
    rows.append(d)
    detail[label] = {k_: (int(v.sum()), n) for k_, v in ev.items()}
    detail[label]["continuation"] = (int(cont.sum()), int(cont_mask.sum()))

print("[stage] loop done", flush=True)
tab = pd.DataFrame(rows).set_index("horizon")
pd.set_option("display.width", 200)
print("\nEVENT x HORIZON PROBABILITY TABLE (TRAIN, %; cost is per-bar mean, rollover-aware)")
print(tab.round(2).to_string())

print("\n95% Wilson CIs (pp) on the three cost-aware direction states")
for lab in tab.index:
    parts = []
    for k_ in ["up-net", "stall", "down-net"]:
        kk, nn = detail[lab][k_]
        lo, hi = wilson(kk, nn)
        parts.append(f"{k_} {100*kk/nn:5.2f} [{lo:5.2f},{hi:5.2f}]")
    print(f"  {lab:>4}  " + "   ".join(parts))

print("\nContinuation vs the 50% null (is the next bar the same sign as the last?)")
for lab in tab.index:
    kk, nn = detail[lab]["continuation"]
    lo, hi = wilson(kk, nn)
    flag = "" if (lo < 50 < hi) else "  <-- CI excludes 50"
    print(f"  {lab:>4}  {100*kk/nn:5.2f}%  [{lo:5.2f}, {hi:5.2f}]  n={nn}{flag}")

ok = tab[(tab["cost/med"] < 0.25) & (tab["n"] >= 500)]
allbad = (tab["cost/med"] > 0.50).all()
print("\n--- pre-committed decision rule ---")
print(f"  horizons with cost/med|move| < 25% and n >= 500: {list(ok.index)}")
print(f"  verdict: {'SUPPORTED' if len(ok) else ('REFUTED' if allbad else 'INCONCLUSIVE')}")

# ---- plot -------------------------------------------------------------------------------------
print("[stage] plotting", flush=True)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
x = np.arange(len(tab))
ax[0].bar(x, 100*tab["cost/med"], color=[PAL[0] if v < .25 else PAL[5] for v in tab["cost/med"]])
ax[0].axhline(25, color=GRAY, ls="--", lw=1.2)
ax[0].annotate("25% gate", xy=(len(x)-1.4, 27), fontsize=9, color="#52514e")
ax[0].set_xticks(x); ax[0].set_xticklabels(tab.index)
ax[0].set_ylabel("cost as % of median |move|"); ax[0].set_xlabel("horizon")
ax[0].set_title("The toll's bite falls with horizon\nblue = clears the 25% gate")

ax[1].plot(x, tab["up-net"], marker="o", color=PAL[0], label="P(up-net)")
ax[1].plot(x, tab["down-net"], marker="o", color=PAL[5], label="P(down-net)")
ax[1].plot(x, tab["stall"], marker="o", color=GRAY, label="P(stall)")
ax[1].plot(x, tab["continuation"], marker="s", ls=":", color=PAL[3], label="P(continuation)")
ax[1].axhline(50, color=GRAY, lw=1, ls="--")
ax[1].set_xticks(x); ax[1].set_xticklabels(tab.index)
ax[1].set_ylabel("probability, %"); ax[1].set_xlabel("horizon")
ax[1].set_title("Direction stays pinned near the base rate at every horizon")
ax[1].legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout()
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x099_prob_ev_btc")
cellplot(fig, 2, "event_horizon_table")
