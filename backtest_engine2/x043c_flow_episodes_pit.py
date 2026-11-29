"""#043c - flow episodes, POINT-IN-TIME. Fixes the look-ahead in x043b.

x043b produced a beautifully monotone decay (+15.97bp early -> -5.76bp late, t to 27) and it was
an artifact of my own construction. Two look-aheads:

  1. progress = volume so far / TOTAL episode volume, where the total runs to the episode's END.
     You cannot know that at the time.
  2. episode MEMBERSHIP itself. An episode is long because flow kept going, so "early in a long
     episode" is a label that already contains the answer.

Both are the survivorship-bug family from the log's method lessons: a label built with future data
placed on a past bar.

WHAT CHANGES HERE. At minute k you know only:
  - an episode started k minutes ago (the trigger used data up to its start)
  - how much signed volume has gone through SINCE then
  - how that compares to episodes that had ALREADY COMPLETED before this one began
    (expanding window over prior episodes only - never this one, never later ones)

Nothing about how long this episode will run, or how big it will get.

Conditioning is therefore on AGE (minutes since trigger, known) and PIT-PROGRESS (volume so far
against the median of previously completed episodes, known). Same null: same episodes, randomised
direction. Same discovery half; the second half stays sealed.

LEDGER: METHOD trial.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
W, HI, LO = 30, 0.90, 0.60
RT_BP = {"btcusdt": 0.16, "ethusdt": 3.17}
rng = np.random.default_rng(43)


def load(sym):
    fs = sorted(glob.glob(os.path.join(DATA, f"binance_{sym}_1m", "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 2000]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    d["sv"] = d.buy_vol - d.sell_vol
    d["ret"] = d.close.pct_change() * 1e4
    cut = d.index.min() + (d.index.max() - d.index.min()) / 2
    return d[d.index <= cut].dropna(subset=["ret"]), cut


def episodes(d):
    cum = d.sv.rolling(W, min_periods=W).sum()
    a = cum.abs().values
    s = np.sign(cum.values)
    hi, lo = np.nanquantile(a, HI), np.nanquantile(a, LO)
    out, i, n = [], 0, len(a)
    while i < n:
        if np.isfinite(a[i]) and a[i] >= hi:
            sgn, j = s[i], i
            while j + 1 < n and np.isfinite(a[j + 1]) and a[j + 1] >= lo and s[j + 1] == sgn:
                j += 1
            if j - i >= 5:
                out.append((i, j, sgn))
            i = j + 1
        else:
            i += 1
    return out


for sym in ("btcusdt", "ethusdt"):
    d, cut = load(sym)
    eps = episodes(d)
    px, sv = d.close.values, d.sv.values
    print("=" * 92)
    print(f"{sym.upper()}  discovery half {d.index.min().date()} -> {d.index.max().date()}"
          f"   episodes {len(eps)}   sealed from {cut.date()}")
    print("=" * 92)

    rows, prior_sizes = [], []
    for (i0, i1, sgn) in eps:
        # capacity yardstick from episodes that FINISHED BEFORE this one started
        ref = np.median(prior_sizes) if len(prior_sizes) >= 20 else np.nan
        run = 0.0
        for k in range(i0, i1 + 1):
            run += abs(sv[k]) if np.isfinite(sv[k]) else 0.0
            age = k - i0
            pit = run / ref if (ref and np.isfinite(ref) and ref > 0) else np.nan
            for h in (5, 15, 60):
                if k + h >= len(px):
                    continue
                rows.append({"age": age, "pit": pit, "h": h,
                             "r": (px[k + h] / px[k] - 1) * 1e4 * sgn, "ep": i0})
        prior_sizes.append(np.nansum(np.abs(sv[i0:i1 + 1])))   # only AFTER it is used

    t = pd.DataFrame(rows).dropna(subset=["r"])
    if not len(t):
        print("  none\n"); continue

    print(f"\n  BY AGE (minutes since the episode triggered - fully known at the time)")
    print(f"     {'age':<12}" + "".join(f"{'h='+str(h):>20}" for h in (5, 15, 60)))
    print(f"     {'':<12}" + "".join(f"{'mean bp':>10}{'t':>5}{'n':>5}" for _ in (5, 15, 60)))
    t["ab"] = pd.cut(t.age, [-1, 4, 9, 19, 39, 10**9],
                     labels=["0-4", "5-9", "10-19", "20-39", "40+"])
    for ab in ["0-4", "5-9", "10-19", "20-39", "40+"]:
        line = f"     {ab:<12}"
        for h in (5, 15, 60):
            g = t[(t.ab == ab) & (t.h == h)].r
            if len(g) < 30:
                line += f"{'-':>10}{'-':>5}{'-':>5}"; continue
            line += (f"{g.mean():>10.3f}{g.mean()/(g.std()/np.sqrt(len(g))):>5.1f}"
                     f"{len(g):>5}")
        print(line)

    tp = t.dropna(subset=["pit"])
    if len(tp):
        print(f"\n  BY PIT-PROGRESS (volume so far / median of PRIOR completed episodes)")
        tp = tp.copy()
        tp["pb"] = pd.cut(tp.pit, [0, .25, .5, 1.0, 2.0, 10**9],
                          labels=["<0.25", "0.25-0.5", "0.5-1", "1-2", ">2"])
        print(f"     {'progress':<12}" + "".join(f"{'h='+str(h):>20}" for h in (5, 15, 60)))
        for pb in ["<0.25", "0.25-0.5", "0.5-1", "1-2", ">2"]:
            line = f"     {pb:<12}"
            for h in (5, 15, 60):
                g = tp[(tp.pb == pb) & (tp.h == h)].r
                if len(g) < 30:
                    line += f"{'-':>10}{'-':>5}{'-':>5}"; continue
                line += (f"{g.mean():>10.3f}{g.mean()/(g.std()/np.sqrt(len(g))):>5.1f}"
                         f"{len(g):>5}")
            print(line)

    flip = {e[0]: rng.choice([-1, 1]) for e in eps}
    t["rn"] = t.r * t.ep.map(flip)
    print(f"\n  POOLED, all episode minutes   (cost {RT_BP[sym]:.2f} bp round trip)")
    for lab, col in (("observed", "r"), ("null (random side)", "rn")):
        line = f"     {lab:<20}"
        for h in (5, 15, 60):
            g = t[t.h == h][col]
            line += (f"{g.mean():>10.3f}{g.mean()/(g.std()/np.sqrt(len(g))):>5.1f}"
                     f"{len(g):>7}")
        print(line)
    print()
