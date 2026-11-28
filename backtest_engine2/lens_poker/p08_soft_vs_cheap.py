"""Poker lens: the OTHER half of game selection - is the cheap seat also a soft one?

p05/p06 measured the RAKE. Rake is not softness. The 12-15 UTC overlap is cheapest
precisely because it is the most liquid, and liquid usually means contested. So:
measure, per pair and per hour, how far the price process departs from a martingale,
GROSS of cost - then cross it against the rake map.

  soft  = departure from efficiency (variance ratio away from 1, autocorrelation != 0)
  cheap = the capture requirement from p06

Bid-ask bounce is the trap here: it manufactures negative autocorrelation, and it scales
with the spread, which itself varies by hour - so the wide-spread hours would look
"inefficient" for a purely mechanical reason. Two defences: (1) mid-quote returns, not
trade prices; (2) measure at 5-min and 15-min sampling where bounce is a much smaller
share of the variance, and report both so the trend with sampling interval is visible.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = {"ec": "EURUSD", "bp": "GBPUSD", "jy": "USDJPY", "ad": "AUDUSD"}
ERA = "2019-01-01"


def load_mid(sym):
    b = pd.read_parquet(f"data/{sym}_bid_1m.parquet", columns=["open_time", "close"])
    a = pd.read_parquet(f"data/{sym}_ask_1m.parquet", columns=["open_time", "close"])
    d = b.merge(a, on="open_time", suffixes=("_b", "_a")).dropna()
    d["open_time"] = pd.to_datetime(d["open_time"])
    d = d[d.open_time >= ERA]
    d["mid"] = (d.close_b + d.close_a) / 2
    d["half_bp"] = (d.close_a - d.close_b) / d.mid * 1e4 / 2
    return d.set_index("open_time")[["mid", "half_bp"]].sort_index()


def stats_for(x):
    """x = a 1-D array of returns within one hour-of-day bucket, already stacked."""
    x = x[np.isfinite(x)]
    if len(x) < 500:
        return np.nan, np.nan
    ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    return ac1, len(x)


rows = []
for sym, name in PAIRS.items():
    d = load_mid(sym)
    lm = np.log(d.mid)
    for step, label in [(5, "5m"), (15, "15m")]:
        r = lm.diff(step).iloc[::step]          # non-overlapping returns
        r = r[np.isfinite(r)]
        hr = r.index.hour
        for h in range(24):
            x = r[hr == h].to_numpy()
            ac1, n = stats_for(x)
            # variance ratio: var of the 2-step sum vs 2 x var of 1 step, same bucket
            if n and n > 500:
                y = x[: len(x) // 2 * 2].reshape(-1, 2).sum(axis=1)
                vr = y.var(ddof=1) / (2 * x.var(ddof=1))
            else:
                vr = np.nan
            rows.append(dict(pair=name, hour=h, sampling=label, ac1=ac1, vr=vr, n=n))
    # hourly median half-spread on the SAME data, for a like-for-like cheapness axis
    hs = d.groupby(d.index.hour).half_bp.median()
    for h, v in hs.items():
        rows.append(dict(pair=name, hour=int(h), sampling="spread", ac1=np.nan,
                         vr=np.nan, n=np.nan, half_bp=v))

t = pd.DataFrame(rows)
t.to_csv("lens_poker/p08_soft_vs_cheap.csv", index=False)

eff = t[t.sampling != "spread"]
print("=== departure from a martingale, by hour (AC1 of non-overlapping mid returns) ===")
for lab in ["5m", "15m"]:
    print(f"\n-- {lab} sampling --")
    print(eff[eff.sampling == lab].pivot(index="pair", columns="hour",
                                         values="ac1").round(3).to_string())

print("\n=== variance ratio (1.0 = martingale) ===")
for lab in ["5m", "15m"]:
    print(f"\n-- {lab} sampling --")
    print(eff[eff.sampling == lab].pivot(index="pair", columns="hour",
                                         values="vr").round(3).to_string())

# --- the cross: cheap vs soft -------------------------------------------------
seat = pd.read_csv("lens_poker/p06_seat.csv")
m = eff[eff.sampling == "15m"].merge(seat, on=["pair", "hour"], how="inner")
m["soft"] = (m.vr - 1.0).abs()
m.to_csv("lens_poker/p08_cross.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 7.5))
for pair, c in zip(PAIRS.values(), ["#3b6ea5", "#c0504d", "#4f8a4f", "#a0761d"]):
    s = m[m.pair == pair]
    ax.scatter(s.capture, s.soft, s=42, c=c, label=pair, alpha=.85)
    for _, r in s.iterrows():
        ax.annotate(int(r.hour), (r.capture, r.soft), fontsize=6.5,
                    xytext=(3, 2), textcoords="offset points")
ax.axvline(20, ls="--", c="k", lw=1)
ax.text(20.5, ax.get_ylim()[1] * .95, "playable rake ->", fontsize=8, va="top")
ax.set_xscale("log")
ax.set_xlabel("CHEAP  <-  capture % of the hour's move needed to clear 5x  ->  expensive")
ax.set_ylabel("SOFT -> |variance ratio - 1| at 15-min sampling")
ax.set_title("Is the cheap seat a soft one?\n"
             "bottom-left = cheap but efficient (no game); bottom-right = expensive and efficient;\n"
             "top-left = the only cell worth hunting in")
ax.legend(fontsize=8)
ax.grid(alpha=.25)
plt.tight_layout()
plt.savefig("lens_poker/p08_cross.png", dpi=115)

print("\n=== the green seats specifically (12-15 UTC, majors) ===")
g = m[(m.hour.between(12, 15))].sort_values(["pair", "hour"])
print(g[["pair", "hour", "capture", "vr", "ac1", "soft", "n"]].round(4).to_string(index=False))
