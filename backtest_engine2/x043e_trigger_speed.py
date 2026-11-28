"""#043e - how much of the 53bp can a FASTER detector actually catch?

x043d showed the whole move happens BEFORE the trigger: +52.94bp in the 30 minutes before it fires,
+1.15bp (t 0.7) after. The detector is structurally late because it waits for a 30-minute backward
sum to cross the 90th percentile.

Entering "at the start of the move" is not available - at that moment nothing has happened yet and
there is no signal. But a FASTER detector is available: shorter accumulation window, lower
threshold. It fires earlier in the move, so more of the move is still ahead of it.

The cost of speed is false alarms: a 5-minute trigger at a low threshold fires constantly on noise.
So the sweep reports both halves of the trade-off:

  pre_bp   move already gone when it fires  (want SMALL)
  post_bp  move remaining after it fires    (want LARGE, and significant)
  n        how many episodes it finds       (a proxy for how trigger-happy it is)

If post_bp stays ~0 at every speed while pre_bp shrinks, the move is not being missed by slowness -
it simply is not predictable from this evidence at any speed.

One observation per episode: enter at trigger, hold to episode end. No overlapping windows.
Discovery half only. METHOD trial.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
RT = 0.16


def load(sym):
    fs = sorted(glob.glob(os.path.join(DATA, f"binance_{sym}_1m", "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 2000]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    d["sv"] = d.buy_vol - d.sell_vol
    cut = d.index.min() + (d.index.max() - d.index.min()) / 2
    return d[d.index <= cut]


def episodes(sv, W, hiq, loq=0.60, minlen=3):
    cum = pd.Series(sv).rolling(W, min_periods=W).sum()
    a, s = cum.abs().values, np.sign(cum.values)
    hi, lo = np.nanquantile(a, hiq), np.nanquantile(a, loq)
    out, i, n = [], 0, len(a)
    while i < n:
        if np.isfinite(a[i]) and a[i] >= hi:
            sgn, j = s[i], i
            while j + 1 < n and np.isfinite(a[j + 1]) and a[j + 1] >= lo and s[j + 1] == sgn:
                j += 1
            if j - i >= minlen:
                out.append((i, j, sgn))
            i = j + 1
        else:
            i += 1
    return out


d = load("btcusdt")
px, sv = d.close.values, d.sv.values
n = len(px)

print("=" * 100)
print("BTCUSDT - detector speed sweep. Can an earlier trigger catch any of the 53bp?")
print("=" * 100)
print(f"{'W':>4}{'thresh':>8}{'episodes':>10}{'pre bp':>9}{'POST bp':>9}{'t':>7}"
      f"{'median':>9}{'win%':>7}{'hold':>6}{'vs cost':>9}")
print("-" * 100)

for W in (5, 10, 15, 30):
    for hiq in (0.90, 0.95, 0.99):
        eps = episodes(sv, W, hiq)
        pre, post, hold = [], [], []
        for i0, i1, s in eps:
            if i0 - W < 0 or i1 >= n:
                continue
            pre.append((px[i0] / px[i0 - W] - 1) * 1e4 * s)
            post.append((px[i1] / px[i0] - 1) * 1e4 * s)
            hold.append(i1 - i0)
        if len(post) < 50:
            print(f"{W:>4}{hiq:>8.2f}{len(eps):>10}   (too few)")
            continue
        pre, post = np.array(pre), np.array(post)
        t = post.mean() / (post.std() / np.sqrt(len(post)))
        print(f"{W:>4}{hiq:>8.2f}{len(post):>10}{pre.mean():>9.2f}{post.mean():>9.2f}{t:>7.1f}"
              f"{np.median(post):>9.2f}{np.mean(post > 0):>6.1%}{np.median(hold):>6.0f}"
              f"{post.mean()/RT:>8.1f}x")
    print()

print("pre bp  = move already gone when the trigger fires (measured over the SAME W it looks back)")
print("POST bp = move remaining, trigger -> episode end. This is the only tradable column.")
print("A high 'vs cost' with t<2 and a negative median is a lottery, not an edge (cf #037).")
