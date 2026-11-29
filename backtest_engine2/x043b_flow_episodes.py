"""#043b - flow EPISODES: does riding sustained one-sided flow ever pay, and what marks the end?

LEDGER: METHOD trial. Discovery half only (first ~6 months); the second half is NOT touched, so
this costs no K and leaves a clean sample if anything here earns a real test.

WHY EPISODES. #043 measured a POOLED correlation of imbalance against forward return: +0.008 at
1min, negative beyond. But pooling throws isolated minutes in with sustained runs, and early in a
run with late. If riding only pays inside sustained episodes and only while the mover is still
working, a pooled number erases it. This conditions properly.

ORDER OF QUESTIONS (the second only matters if the first says yes):
  Q1 does riding a sustained episode pay at all, conditional on how deep in you are?
  Q2 if so, what observable marks the end - age, progress, or price-response decay (Kyle's lambda)?

EPISODE DEFINITION. Rolling 30-min sum of signed volume. Starts when |cum| crosses a HIGH
threshold, continues while it holds above a LOW one with the same sign - hysteresis, so it does not
flicker in and out on every wobble.

NULL. Keep every episode exactly where it is - same start, duration, size, time of day - and
randomise only its DIRECTION. That isolates the one question that matters: is the SIDE informative,
or just the activity? Same trick that gave a clean 0.000 null in the persistence test.

NOISE FLOOR, declared before running: the grid below is ~5 progress buckets x 3 horizons x 2
symbols = 30 cells. The log's table puts the expected max |t| from pure noise at ~2.5 for 25 cells.
So a best cell needs to beat ~2.5, not 2.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
W = 30                 # minutes in the rolling signed-volume sum
HI, LO = 0.90, 0.60    # entry / exit quantiles of |cum| (hysteresis)
RT_BP = {"btcusdt": 0.16, "ethusdt": 3.17}
rng = np.random.default_rng(41)


def load(sym):
    fs = sorted(glob.glob(os.path.join(DATA, f"binance_{sym}_1m", "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 2000]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    d["sv"] = d.buy_vol - d.sell_vol
    d["tv"] = d.buy_vol + d.sell_vol
    d["ret"] = d.close.pct_change() * 1e4
    # DISCOVERY HALF ONLY
    cut = d.index.min() + (d.index.max() - d.index.min()) / 2
    return d[d.index <= cut].dropna(subset=["ret"]), cut


def episodes(d):
    """Hysteresis on the rolling signed-volume sum. Returns list of (start_i, end_i, sign)."""
    cum = d.sv.rolling(W, min_periods=W).sum()
    a = cum.abs()
    hi, lo = a.quantile(HI), a.quantile(LO)
    v, s = cum.values, np.sign(cum.values)
    out, i, n = [], 0, len(v)
    while i < n:
        if np.isfinite(a.values[i]) and a.values[i] >= hi:
            sgn = s[i]
            j = i
            while j + 1 < n and np.isfinite(a.values[j + 1]) and \
                    a.values[j + 1] >= lo and s[j + 1] == sgn:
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
    px = d.close.values
    sv = d.sv.values
    tv = d.tv.values
    print("=" * 96)
    print(f"{sym.upper()}  discovery half: {d.index.min().date()} -> {d.index.max().date()}"
          f"   ({len(d):,} min)   sealed from {cut.date()}")
    print(f"  episodes: {len(eps)}   median length {np.median([e[1]-e[0] for e in eps]):.0f} min"
          f"   covering {sum(e[1]-e[0] for e in eps)/len(d):.1%} of minutes")
    print("=" * 96)

    rows = []
    for (i0, i1, sgn) in eps:
        L = i1 - i0
        tot = np.nansum(np.abs(sv[i0:i1 + 1]))
        if tot <= 0:
            continue
        for k in range(i0, i1 + 1):
            prog = np.nansum(np.abs(sv[i0:k + 1])) / tot     # 0..1 through THIS episode
            for h in (5, 15, 60):
                if k + h >= len(px):
                    continue
                r = (px[k + h] / px[k] - 1) * 1e4 * sgn       # signed WITH the episode
                rows.append({"prog": prog, "h": h, "r": r, "age": k - i0, "ep": i0, "sgn": sgn})
    t = pd.DataFrame(rows)
    if not len(t):
        print("  no episodes\n")
        continue

    # ---- Q1: does riding pay, by progress through the episode? ----
    t["pb"] = pd.cut(t.prog, [0, .2, .4, .6, .8, 1.0], labels=["0-20%", "20-40%",
                                                               "40-60%", "60-80%", "80-100%"])
    print(f"\n  Q1  forward return in bp, SIGNED WITH the episode "
          f"(cost {RT_BP[sym]:.2f} bp round trip)")
    print(f"     {'progress':<10}" + "".join(f"{'h='+str(h):>22}" for h in (5, 15, 60)))
    print(f"     {'':<10}" + "".join(f"{'mean':>10}{'t':>6}{'n':>6}" for _ in (5, 15, 60)))
    for pb in ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]:
        line = f"     {pb:<10}"
        for h in (5, 15, 60):
            g = t[(t.pb == pb) & (t.h == h)].r
            if len(g) < 30:
                line += f"{'-':>10}{'-':>6}{'-':>6}"
                continue
            tt = g.mean() / (g.std() / np.sqrt(len(g)))
            line += f"{g.mean():>10.3f}{tt:>6.1f}{len(g):>6}"
        print(line)

    # ---- NULL: same episodes, randomised direction ----
    flip = {e[0]: rng.choice([-1, 1]) for e in eps}
    t["rn"] = t.r * t.ep.map(flip) * t.sgn / t.sgn     # re-sign with a random side
    print(f"\n     NULL (same episodes, random direction):")
    line = f"     {'all':<10}"
    for h in (5, 15, 60):
        g = t[t.h == h].rn
        tt = g.mean() / (g.std() / np.sqrt(len(g)))
        line += f"{g.mean():>10.3f}{tt:>6.1f}{len(g):>6}"
    print(line)
    line = f"     {'observed':<10}"
    for h in (5, 15, 60):
        g = t[t.h == h].r
        tt = g.mean() / (g.std() / np.sqrt(len(g)))
        line += f"{g.mean():>10.3f}{tt:>6.1f}{len(g):>6}"
    print(line)
    print()
