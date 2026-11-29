"""Poker lens Q1c: is the 21:00 hole real behaviour, or a handful of bad ticks?

A bad tick adds an up-move and a down-move of equal size: churn rises, net does not.
That survives coarser sampling, so q04's 5-min check does NOT clear it. The log already
records a bid-quote artefact at 21:00 in this dataset (#016i/j), so the burden of proof
sits with the finding.

Three defences:
  1. winsorise minute returns at the 99.5th percentile OF THAT PAIR-HOUR, so a few
     extreme prints cannot carry the measure
  2. a trimmed churn estimator: drop the largest 2 moves in every hour before summing
  3. count how extreme the hour actually is - share of minutes beyond 5 within-hour MADs

Also fixes the USDMXN spread reading, which came out as 0.0 in the earlier aggregation
while bid==ask never occurs - so the bug is mine.
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = {"EC": "EURUSD", "BP": "GBPUSD", "AD": "AUDUSD", "NZ": "NZDUSD",
         "CD": "USDCAD", "SF": "USDCHF", "JY": "USDJPY", "ME": "USDMXN"}
MIN_YEAR = 2015
rng = np.random.default_rng(3)

g = rng.standard_normal((80000, 60))
B_RAW = (np.abs(g.sum(1)) / np.abs(g).sum(1)).mean()
# the trimmed benchmark must be computed the same way as the trimmed statistic
gs = np.sort(np.abs(g), axis=1)[:, :-2]
B_TRIM = (np.abs(g.sum(1)) / gs.sum(1)).mean()
print(f"benchmark raw {B_RAW:.4f}   benchmark drop-2-largest {B_TRIM:.4f}\n")

rows = []
spread_rows = []
for sym, name in PAIRS.items():
    files = [f for f in sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet"))
             if int(os.path.basename(f)[:4]) >= MIN_YEAR]
    d = pd.concat([pd.read_parquet(f, columns=["time", "bid", "ask"]) for f in files],
                  ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    d = d[(d.bid > 0) & (d.ask >= d.bid)]
    d = d[d["time"].dt.dayofweek < 5].sort_values("time")
    d["mid"] = (d.bid + d.ask) / 2
    d["half_bp"] = (d.ask - d.bid) / d.mid * 1e4 / 2
    d["hour"] = d["time"].dt.hour
    d["date"] = d["time"].dt.date
    d["r"] = np.log(d.mid).diff() * 1e4
    nb = (d.date != d.date.shift()) | (d.hour != d.hour.shift())
    d.loc[nb, "r"] = np.nan

    # the spread question, done plainly
    sp = d.groupby("hour").half_bp.median()
    for h, v in sp.items():
        spread_rows.append(dict(pair=name, hour=int(h), half_bp=float(v)))

    dd = d.dropna(subset=["r"])
    for h, gh in dd.groupby("hour"):
        cap = gh.r.abs().quantile(0.995)
        by_day = gh.groupby("date").r
        net = by_day.sum()
        churn = by_day.apply(lambda x: x.abs().sum())
        # winsorised
        w = gh.assign(rw=gh.r.clip(-cap, cap)).groupby("date").rw
        net_w, churn_w = w.sum(), w.apply(lambda x: x.abs().sum())
        # trimmed: drop the 2 largest |moves| in the hour
        churn_t = by_day.apply(lambda x: np.sort(np.abs(x))[:-2].sum() if len(x) > 3 else np.nan)
        mad = gh.r.sub(gh.r.median()).abs().median()
        rows.append(dict(
            pair=name, hour=int(h), ndays=len(net),
            e_raw=float((net.abs() / churn.replace(0, np.nan)).mean()),
            e_wins=float((net_w.abs() / churn_w.replace(0, np.nan)).mean()),
            e_trim=float((net.abs() / churn_t.replace(0, np.nan)).mean()),
            tail_share=float((gh.r.abs() > 5 * mad).mean()),
            half_bp=float(gh.half_bp.median())))
    print(f"{name} done")

T = pd.DataFrame(rows)
S = pd.DataFrame(spread_rows)
T.to_csv("lens_poker/q05_outlier.csv", index=False)

T["d_raw"] = T.e_raw - B_RAW
T["d_wins"] = T.e_wins - B_RAW
T["d_trim"] = T.e_trim - B_TRIM

print("\n=== the 21:00 hole under each estimator (negative = churns more than noise) ===")
print(T[T.hour.isin([20, 21, 22])][["pair", "hour", "d_raw", "d_wins", "d_trim",
                                    "tail_share", "half_bp", "ndays"]]
      .round(4).to_string(index=False))

print("\n=== USDMXN spread by hour, computed plainly ===")
print(S[S.pair == "USDMXN"].set_index("hour").half_bp.round(4).to_string())
print("\nmedian half-spread by pair (bp):")
print(S.groupby("pair").half_bp.median().round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
for p in T.pair.unique():
    s = T[T.pair == p].sort_values("hour")
    axes[0].plot(s.hour, s.d_raw, lw=1.3, label=p)
    axes[1].plot(s.hour, s.d_wins, lw=1.3, label=p)
    axes[2].plot(s.hour, s.d_trim, lw=1.3, label=p)
for a, t in zip(axes, ["raw", "winsorised at 99.5th pct", "drop 2 largest moves"]):
    a.axhline(0, c="k", lw=1, ls="--")
    a.set_title(f"departure from noise - {t}")
    a.set_xlabel("hour (UTC)")
    a.grid(alpha=.25)
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.savefig("lens_poker/q05_outlier.png", dpi=115)
