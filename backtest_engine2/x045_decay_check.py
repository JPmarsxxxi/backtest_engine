"""#045 - the DECAY CHECK #044 never had. Nine years of BTCUSDT, year by year.

#044 passed a pre-registered sealed test, but on six months of a ONE-YEAR sample - because FTMO's
terminal only retains ~1yr of ticks. The decay-first gate is this log's most reliable killer (4-for-4,
and it killed A02 yesterday), and #044 had never faced it.

Binance's tape reaches back to 2017. So: run the SAME signal on Binance prices alone, 2017-2026.
No FTMO, no CFD spread - the venue realism is lost, the point is the SHAPE ACROSS ERAS.

READ IT AS: is the edge present across years, or concentrated in the recent window? A02's era split
looked like 5.46x / 0.13x / 7.44x / 0.02x / 4.14x - ALTERNATING, which is noise, not decay.

DEVIATION FROM THE REGISTERED SPEC, stated: thresholds are recomputed MONTHLY rather than daily
(still expanding, still PIT, still prior-data-only). Daily expanding quantiles over 3,300 days of a
growing 4.7M-row array is too slow to be worth it; monthly changes the threshold path slightly.

Costs: Binance-only, so figures are GROSS. FTMO's measured round trip is 0.109 bp - small against
the per-trade numbers, but it is not charged here and must not be forgotten when comparing.
"""
import glob, os
import numpy as np, pandas as pd

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
fs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
d = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 2000]).sort_index()
d = d[~d.index.duplicated(keep="first")]
d = d[(d.buy_vol + d.sell_vol) > 0]
print(f"BTCUSDT {len(d):,} minutes   {d.index.min()} -> {d.index.max()}")

sv = d.buy_vol - d.sell_vol
tv = (d.buy_vol + d.sell_vol).replace(0, np.nan)
sig = sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum()
av, sgn = sig.abs().values, np.sign(sig.values)
px, n = d.close.values, len(d)

mcode = pd.factorize(pd.PeriodIndex(d.index, freq="M"))[0]
hi = np.full(n, np.nan); lo = np.full(n, np.nan)
for mm in range(3, mcode.max() + 1):                 # 3-month warm-up
    prior = av[mcode < mm]; prior = prior[np.isfinite(prior)]
    if len(prior) < 20000: continue
    sel = mcode == mm
    hi[sel] = np.quantile(prior, 0.90); lo[sel] = np.quantile(prior, 0.60)

E, i = [], 0
while i < n:
    if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
        s0, k = sgn[i], i
        while k + 1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                and av[k+1] >= lo[k+1] and sgn[k+1] == s0:
            k += 1
        E.append((i, k, s0)); i = k + 1
    else:
        i += 1

rows = []
for i0, i1, s0 in E:
    e = i0 + 1
    if e >= i1 or i1 >= n: continue
    rows.append({"t": d.index[i0], "r": (px[i1]/px[e] - 1) * 1e4 * s0})
t = pd.DataFrame(rows)
t["yr"] = t.t.dt.year
print(f"{len(t):,} trades\n")

print(f"{'year':<7}{'n':>7}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}{'drop-best-10':>14}")
print("-" * 61)
for y, g in t.groupby("yr"):
    v = g.r.values
    if len(v) < 100: 
        print(f"{y:<7}{len(v):>7}   (thin)"); continue
    tt = v.mean() / (v.std() / np.sqrt(len(v)))
    print(f"{y:<7}{len(v):>7}{v.mean():>10.2f}{tt:>7.1f}{np.median(v):>9.2f}"
          f"{np.mean(v>0):>6.1%}{np.sort(v)[:-10].mean():>14.2f}")
v = t.r.values
print("-" * 61)
print(f"{'ALL':<7}{len(v):>7}{v.mean():>10.2f}{v.mean()/(v.std()/np.sqrt(len(v))):>7.1f}"
      f"{np.median(v):>9.2f}{np.mean(v>0):>6.1%}{np.sort(v)[:-10].mean():>14.2f}")
print(f"\nyears positive: {(t.groupby('yr').r.mean() > 0).sum()} of {t.yr.nunique()}")
print("GROSS (no spread charged). FTMO round trip is 0.109 bp.")
