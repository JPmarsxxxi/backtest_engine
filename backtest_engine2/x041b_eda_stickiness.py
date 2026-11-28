"""Is 'level defence' just QUOTE STALENESS?

The block bootstrap resamples RETURNS. That destroys a property of the real series it never
reproduces: a real minute bar often carries the SAME mid as the previous minute, because the quote
simply did not move. Those consecutive identical prints all count as separate 'touches' of one
level, inflating the observed count against a null that scatters them.

If so, 'price returns to a defended level' is really 'the quote sat still', which is a data
property, not a market one - the same class of error as the Dukascopy vb/va trap.

TEST: collapse consecutive identical prices into ONE visit, so a level is counted once per ARRIVAL
rather than once per minute. If the excess disappears, staleness was the whole story.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BLOCK, DRAWS = 30, 15
rng = np.random.default_rng(23)
SETS = [("EURUSD", "duka_eurusd_days", 1e-5), ("US500", "duka_us500_days", 0.01)]


def max_minutes(px, tick):
    """touches counted per MINUTE (what was measured before)"""
    k = np.round(px / tick).astype(np.int64)
    return np.bincount(k - k.min()).max()


def max_visits(px, tick):
    """touches counted per ARRIVAL - consecutive identical levels collapse to one"""
    k = np.round(px / tick).astype(np.int64)
    k = k[np.concatenate([[True], np.diff(k) != 0])]     # drop repeats
    if len(k) == 0:
        return 0
    return np.bincount(k - k.min()).max()


for label, folder, tick in SETS:
    fs = sorted(glob.glob(os.path.join(DATA, folder, "*.parquet")))
    fs = [f for f in fs if os.path.getsize(f) > 2000][-500:]
    stale, mrow, vrow = [], [], []
    for f in fs:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if not len(d) or "vb" not in d.columns:
            continue
        px = ((d.bid + d.ask) / 2)[(d.vb + d.va) > 0].dropna().values.astype(float)
        if len(px) < 400:
            continue
        k = np.round(px / tick).astype(np.int64)
        stale.append(np.mean(np.diff(k) == 0))

        r = np.diff(px); n = len(r); nb = int(np.ceil(n / BLOCK))
        om, ov = max_minutes(px, tick), max_visits(px, tick)
        nm, nv = [], []
        for _ in range(DRAWS):
            st = rng.integers(0, max(n - BLOCK, 1), size=nb)
            r2 = np.concatenate([r[s:s + BLOCK] for s in st])[:n]
            sim = np.concatenate([[px[0]], px[0] + np.cumsum(r2)])
            nm.append(max_minutes(sim, tick))
            nv.append(max_visits(sim, tick))
        mrow.append((om, np.mean(nm)))
        vrow.append((ov, np.mean(nv)))

    m = np.array(mrow, float); v = np.array(vrow, float)
    print("=" * 70)
    print(f"{label}   {len(m)} days")
    print("=" * 70)
    print(f"  share of minutes where the quote did NOT move: {np.mean(stale):.1%}")
    print()
    print(f"  {'counting':<26}{'obs':>8}{'null':>8}{'ratio':>8}")
    print(f"  {'per MINUTE (as measured)':<26}{np.median(m[:,0]):>8.1f}"
          f"{np.median(m[:,1]):>8.1f}{np.median(m[:,0])/np.median(m[:,1]):>8.2f}")
    print(f"  {'per ARRIVAL (staleness out)':<26}{np.median(v[:,0]):>8.1f}"
          f"{np.median(v[:,1]):>8.1f}{np.median(v[:,0])/np.median(v[:,1]):>8.2f}")
    print()
print("null = 1.00. If the ARRIVAL ratio collapses to ~1.00, the effect was quote staleness.")
