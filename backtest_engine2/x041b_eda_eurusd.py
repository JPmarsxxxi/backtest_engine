"""EURUSD EDA - measurements only. No claims, no verdicts, no strategy.

DISCIPLINE (after the vb/va trap): every measurement carries an explicit NULL. Several things here
are TRUE BY CONSTRUCTION - intraday volume is U-shaped, volume correlates with |return|, prices
cluster on round numbers - so measuring them raw produces a confident yes that means nothing.
Each section therefore states what would be guaranteed, and measures the DEVIATION from it.

Sections:
  0. Hygiene - is the volume real, what fraction of bars are padding
  1. TWAP regularity   (idea 2) - is per-minute volume TOO EVEN vs a random-arrival null
  2. Absorption        (idea 3) - high volume, low range: the residual after the known relation
  3. Level defence     (idea 4) - repeated touches of one price vs a shuffled-path null
  4. One-sided runs    (idea 5) - runs of same-direction quote revisions vs a coin-flip null
  5. Round numbers     (idea 10) - clustering AND whether behaviour differs there
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
rng = np.random.default_rng(0)

files = sorted(glob.glob(os.path.join(DATA, "duka_eurusd_days", "*.parquet")))
print(f"EURUSD 1-min days on disk: {len(files)}")

# load a manageable dense slice: last 500 trading days
use = files[-500:]
d = pd.concat([pd.read_parquet(f) for f in use])
d = d[~d.index.duplicated(keep="first")].sort_index()
d["mid"] = (d.bid + d.ask) / 2
d["v"] = d.vb + d.va
d["date"] = d.index.date
d["hm"] = d.index.hour * 60 + d.index.minute
print(f"loaded {len(d):,} minutes, {d.date.nunique()} days, "
      f"{d.index.min().date()} -> {d.index.max().date()}")

# ---------------------------------------------------------------- 0. hygiene
print("\n" + "=" * 74)
print("0. HYGIENE - is this volume real?")
print("=" * 74)
print(f"  bars with v == 0 (padding):        {(d.v == 0).mean():.2%}")
print(f"  bars with bid == ask:              {(d.bid == d.ask).mean():.2%}")
r = d.mid.pct_change() * 1e4
print(f"  corr(volume, |return|):            {d.v.corr(r.abs()):+.3f}   "
      f"(expect clearly positive if volume is real)")
print(f"  median half-spread:                {((d.ask-d.bid)/d.mid*1e4/2).median():.3f} bp")

live = d[d.v > 0].copy()
live["ret"] = live.mid.pct_change() * 1e4

# ---------------------------------------------------------------- 1. TWAP regularity
print("\n" + "=" * 74)
print("1. TWAP REGULARITY (idea 2) - is volume TOO EVEN to be a crowd?")
print("=" * 74)
print("  GUARANTEED: intraday volume is U-shaped. So we do NOT measure raw dispersion - we")
print("  measure dispersion WITHIN each hour, against a Poisson/random-arrival null.")
print("  Index = CV_observed / CV_poisson.  ~1 = random arrivals.  <<1 = suspiciously even.")
print()
rows = []
for (dt, hh), g in live.groupby([live.date, live.index.hour]):
    if len(g) < 30 or g.v.mean() <= 0:
        continue
    cv_obs = g.v.std() / g.v.mean()
    cv_pois = 1.0 / np.sqrt(g.v.mean())          # CV of a Poisson count with that mean
    rows.append({"date": dt, "hour": hh, "idx": cv_obs / cv_pois, "vol": g.v.mean()})
tw = pd.DataFrame(rows)
print(f"  hour-blocks measured: {len(tw):,}")
print(f"  regularity index: median {tw.idx.median():.2f}   p05 {tw.idx.quantile(.05):.2f}   "
      f"p95 {tw.idx.quantile(.95):.2f}")
print(f"  share of hour-blocks BELOW 1.0 (more even than random): {(tw.idx < 1).mean():.2%}")
print("\n  by UTC hour (median index):")
for h, g in tw.groupby("hour"):
    if len(g) < 50:
        continue
    print(f"    {h:02d}:00   idx {g.idx.median():6.2f}   n={len(g):>5}")

# ---------------------------------------------------------------- 2. absorption
print("\n" + "=" * 74)
print("2. ABSORPTION (idea 3) - high volume, LOW range")
print("=" * 74)
print("  GUARANTEED: volume and |return| correlate (+0.4 to +0.5). So absorption is the")
print("  RESIDUAL: given this minute's volume, was the move unusually small?")
print()
x = live.dropna(subset=["ret"]).copy()
x["lv"] = np.log1p(x.v)
x["absr"] = x.ret.abs()
# expected |move| given volume, by volume decile
x["vd"] = pd.qcut(x.lv, 10, labels=False, duplicates="drop")
exp = x.groupby("vd").absr.median()
x["resid"] = x.absr - x.vd.map(exp)
absorbed = x.resid < x.resid.quantile(0.10)      # much less movement than the volume implies
print(f"  minutes flagged as ABSORPTION (bottom decile residual): {absorbed.sum():,}")
print(f"  mean volume there {x[absorbed].v.mean():.1f} vs overall {x.v.mean():.1f}  "
      f"({x[absorbed].v.mean()/x.v.mean():.2f}x)")
print("\n  what happens in the NEXT 15 min after an absorption minute?")
fwd = x.mid.shift(-15) / x.mid - 1
fwd = fwd * 1e4
print(f"    |move| after absorption : {fwd[absorbed].abs().mean():7.2f} bp   n={absorbed.sum():,}")
print(f"    |move| after all minutes: {fwd.abs().mean():7.2f} bp")
print(f"    ratio: {fwd[absorbed].abs().mean()/fwd.abs().mean():.3f}   "
      f"(NULL = 1.00 means absorption tells you nothing about the next move's size)")

# ---------------------------------------------------------------- 3. level defence
print("\n" + "=" * 74)
print("3. LEVEL DEFENCE (idea 4) - price touching ONE level repeatedly")
print("=" * 74)
print("  NULL: a random walk also revisits levels. We compare the observed count of repeated")
print("  touches per day against the SAME path shuffled (returns permuted, same distribution).")
print()
obs_c, null_c = [], []
for dt, g in live.groupby(live.date):
    if len(g) < 500:
        continue
    px = g.mid.values
    tick = 1e-5
    lv = np.round(px / tick).astype(np.int64)
    obs_c.append(pd.Series(lv).value_counts().max())
    rr = np.diff(px)
    rng.shuffle(rr)
    sim = np.concatenate([[px[0]], px[0] + np.cumsum(rr)])
    null_c.append(pd.Series(np.round(sim / tick).astype(np.int64)).value_counts().max())
obs_c, null_c = np.array(obs_c), np.array(null_c)
print(f"  days measured: {len(obs_c)}")
print(f"  max touches of a single level - OBSERVED median {np.median(obs_c):.0f}, "
      f"SHUFFLED null median {np.median(null_c):.0f}")
print(f"  ratio observed/null: {np.median(obs_c)/np.median(null_c):.3f}   (NULL = 1.00)")
print(f"  share of days where observed > null: {(obs_c > null_c).mean():.2%}  (NULL = 50%)")

# ---------------------------------------------------------------- 4. one-sided runs
print("\n" + "=" * 74)
print("4. ONE-SIDED RUNS (idea 5) - consecutive same-direction moves")
print("=" * 74)
print("  NULL: a fair coin. Runs of length k occur at rate 2^-k by chance.")
print()
s = np.sign(live.ret.dropna().values)
s = s[s != 0]
runs, cur = [], 1
for i in range(1, len(s)):
    if s[i] == s[i - 1]:
        cur += 1
    else:
        runs.append(cur); cur = 1
runs = np.array(runs)
print(f"  moves: {len(s):,}   runs: {len(runs):,}   mean run {runs.mean():.3f} (coin null = 2.000)")
for k in (3, 5, 7, 10):
    obs = (runs >= k).mean()
    null = 0.5 ** (k - 1)
    print(f"    runs >= {k:>2}:  observed {obs:8.5f}   coin null {null:8.5f}   "
          f"ratio {obs/null:6.3f}")

# ---------------------------------------------------------------- 5. round numbers
print("\n" + "=" * 74)
print("5. ROUND NUMBERS (idea 10)")
print("=" * 74)
print("  Clustering alone is guaranteed and uninformative. The question is whether BEHAVIOUR")
print("  differs at round levels: spread, and what the price does next.")
print()
live["pip"] = (np.round(live.mid * 10000) % 100).astype(int)   # position within a 100-pip figure
live["is_00"] = live.pip == 0
live["is_50"] = live.pip == 50
live["half_bp"] = (live.ask - live.bid) / live.mid * 1e4 / 2
print(f"  minutes at x.xx00 (round figure): {live.is_00.mean():.3%}  "
      f"(uniform null = {1/100:.3%})")
print(f"  minutes at x.xx50 (half figure):  {live.is_50.mean():.3%}  "
      f"(uniform null = {1/100:.3%})")
print()
print(f"  median half-spread AT round figure : {live[live.is_00].half_bp.median():.3f} bp")
print(f"  median half-spread elsewhere       : {live[~live.is_00].half_bp.median():.3f} bp")
f15 = (live.mid.shift(-15) / live.mid - 1) * 1e4
print(f"\n  |move| over next 15m at round figure: {f15[live.is_00].abs().mean():.2f} bp")
print(f"  |move| over next 15m elsewhere      : {f15[~live.is_00].abs().mean():.2f} bp")
print(f"  ratio {f15[live.is_00].abs().mean()/f15[~live.is_00].abs().mean():.3f}   (NULL = 1.00)")

print("\n" + "=" * 74)
print("Measurements only. Nothing above is a claim about tradability.")
