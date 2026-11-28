"""The two controls that decide whether the live EURUSD results survive.

Both live results (absorption 1.27x, level defence 1.42x) have the same possible explanation:
VOLATILITY CLUSTERING. Quiet stretches make price sit still, which by itself produces repeated
touches of one level AND volume arriving without movement. Neither number means anything until
that is ruled out.

CONTROL A - level defence. The first null shuffled ALL returns of a day, which destroys volatility
clustering, so a quiet-then-busy day looks nothing like its null. Replace it with a BLOCK
bootstrap: resample contiguous 30-minute blocks. Local clustering survives inside each block, so
the null now contains the confound. If 1.42x holds against THIS, it is structure, not arithmetic.

CONTROL B - absorption. The first test compared absorption minutes against the AVERAGE minute -
but absorption minutes carry 1.96x average volume, and volume predicts future volatility. So the
1.27x could be entirely "busy now -> busy later". Compare absorption minutes only against
NON-absorption minutes IN THE SAME VOLUME DECILE.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
rng = np.random.default_rng(7)

files = sorted(glob.glob(os.path.join(DATA, "duka_eurusd_days", "*.parquet")))
files = [f for f in files if os.path.getsize(f) > 2000][-500:]
d = pd.concat([pd.read_parquet(f) for f in files])
d = d[~d.index.duplicated(keep="first")].sort_index()
d["mid"] = (d.bid + d.ask) / 2
d["v"] = d.vb + d.va
d["date"] = d.index.date
live = d[d.v > 0].copy()
live["ret"] = live.mid.pct_change() * 1e4
print(f"EURUSD {len(live):,} live minutes, {live.date.nunique()} days\n")

# ================================================================ CONTROL A
print("=" * 74)
print("CONTROL A - level defence against a BLOCK bootstrap (keeps vol clustering)")
print("=" * 74)

BLOCK = 30


def max_touches(px, tick=1e-5):
    return pd.Series(np.round(px / tick).astype(np.int64)).value_counts().max()


obs, null_shuf, null_block = [], [], []
for dt, g in live.groupby(live.date):
    if len(g) < 500:
        continue
    px = g.mid.values
    obs.append(max_touches(px))

    r = np.diff(px)
    # (i) the ORIGINAL null: full shuffle, destroys clustering
    r1 = r.copy(); rng.shuffle(r1)
    null_shuf.append(max_touches(np.concatenate([[px[0]], px[0] + np.cumsum(r1)])))

    # (ii) the HONEST null: resample contiguous blocks, clustering survives inside them
    nb = int(np.ceil(len(r) / BLOCK))
    starts = rng.integers(0, max(len(r) - BLOCK, 1), size=nb)
    r2 = np.concatenate([r[s:s + BLOCK] for s in starts])[:len(r)]
    null_block.append(max_touches(np.concatenate([[px[0]], px[0] + np.cumsum(r2)])))

obs = np.array(obs); null_shuf = np.array(null_shuf); null_block = np.array(null_block)
print(f"  days: {len(obs)}")
print(f"\n  {'':<26}{'median':>9}{'ratio':>9}{'days obs>null':>16}")
print(f"  {'observed':<26}{np.median(obs):>9.0f}{'':>9}{'':>16}")
print(f"  {'vs FULL shuffle (old)':<26}{np.median(null_shuf):>9.0f}"
      f"{np.median(obs)/np.median(null_shuf):>9.2f}{(obs>null_shuf).mean():>15.1%}")
print(f"  {'vs BLOCK bootstrap (new)':<26}{np.median(null_block):>9.0f}"
      f"{np.median(obs)/np.median(null_block):>9.2f}{(obs>null_block).mean():>15.1%}")
print("\n  null = 1.00 ratio and 50% of days. If the block ratio collapses toward 1.00,")
print("  the original 1.42x was volatility clustering, not anyone defending a price.")

# ================================================================ CONTROL B
print("\n" + "=" * 74)
print("CONTROL B - absorption compared WITHIN the same volume decile")
print("=" * 74)

x = live.dropna(subset=["ret"]).copy()
x["vd"] = pd.qcut(np.log1p(x.v), 10, labels=False, duplicates="drop")
med = x.groupby("vd").ret.apply(lambda s: s.abs().median())
x["resid"] = x.ret.abs() - x.vd.map(med)
x["fwd"] = ((x.mid.shift(-15) / x.mid - 1) * 1e4).abs()

# absorption = bottom decile of residual WITHIN its own volume decile
x["absorb"] = x.groupby("vd").resid.transform(lambda s: s < s.quantile(0.10))
xx = x.dropna(subset=["fwd"])

glob_abs = xx[xx.resid < xx.resid.quantile(0.10)]
print(f"  NAIVE (old): absorption vs ALL minutes")
print(f"    after absorption {glob_abs.fwd.mean():.2f} bp | all {xx.fwd.mean():.2f} bp"
      f" | ratio {glob_abs.fwd.mean()/xx.fwd.mean():.3f}")
print(f"    mean volume of those minutes: {glob_abs.v.mean()/xx.v.mean():.2f}x the average"
      f"  <- the confound")

print(f"\n  CONTROLLED (new): within each volume decile")
print(f"  {'vol decile':<12}{'absorb bp':>11}{'other bp':>10}{'ratio':>8}{'n absorb':>10}")
rat = []
for vd, g in xx.groupby("vd"):
    a = g[g.absorb].fwd.mean(); b = g[~g.absorb].fwd.mean()
    if np.isnan(a) or np.isnan(b) or b == 0:
        continue
    rat.append((a / b, (g.absorb).sum()))
    print(f"  {int(vd):<12}{a:>11.2f}{b:>10.2f}{a/b:>8.3f}{int(g.absorb.sum()):>10,}")

w = np.array([n for _, n in rat], dtype=float)
r_ = np.array([r for r, _ in rat])
print(f"\n  volume-weighted mean ratio: {np.average(r_, weights=w):.3f}   (null = 1.000)")
print("  If this sits at ~1.00 while the naive number was 1.27, the original result was")
print("  volume predicting volatility - nothing to do with absorption.")
