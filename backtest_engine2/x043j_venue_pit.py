"""#043j - fix the look-ahead in the thresholds, then test parameter insensitivity.

BUG BEING FIXED. The entry/exit thresholds were full-sample quantiles of |rolling signed volume|:
    hi, lo = nanquantile(a, 0.90), nanquantile(a, 0.60)
computed over the whole discovery half, i.e. using data from after each trigger. At minute k you
cannot know the sample's 90th percentile.

FIX. Expanding-window quantiles from PAST data only, recomputed daily and applied forward. Warm-up
of 30 days before any trigger is allowed. The thresholds stop being fixed numbers and become
"the top 10% of flow bursts seen SO FAR", which adapts on its own.

Then sweep W for insensitivity (Ch.9): if the result lives only at exactly W=5 it is a fitted
knife-edge and the sealed half will kill it. Discovery half only. METHOD trial.
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna()
fm["mid"] = (fm.bid + fm.ask) / 2

bs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
b = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
b = b[~b.index.duplicated(keep="first")]
b["sv"] = b.buy_vol - b.sell_vol
j = b.join(fm[["bid", "ask", "mid"]], how="inner").dropna(subset=["sv", "mid"])
cut = j.index.min() + (j.index.max() - j.index.min()) / 2
j = j[j.index <= cut]
fbid, fask, n = j.bid.values, j.ask.values, len(j)
day = pd.Series(j.index.date, index=j.index)

def run(W, hq=0.90, lq=0.60, warm=30):
    cum = j.sv.rolling(W, min_periods=W).sum()
    a, s = cum.abs(), np.sign(cum.values)
    # EXPANDING quantiles, computed on data up to the END OF THE PRIOR DAY, applied forward
    dmax = a.groupby(day).max()                      # daily summary, cheap and PIT
    hi_by_day = dmax.expanding(min_periods=warm).quantile(hq).shift(1)
    lo_by_day = dmax.expanding(min_periods=warm).quantile(lq).shift(1)
    hi = day.map(hi_by_day).values
    lo = day.map(lo_by_day).values
    av = a.values
    E, i = [], 0
    while i < n:
        if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
            sgn, k = s[i], i
            while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                    and av[k+1] >= lo[k+1] and s[k+1] == sgn:
                k += 1
            E.append((i, k, sgn)); i = k + 1
        else:
            i += 1
    r = []
    for i0, i1, sg in E:
        e = i0 + 1
        if e >= i1 or i1 >= n: continue
        r.append(((fbid[i1]/fask[e]-1)*1e4) if sg > 0 else ((fask[i1]/fbid[e]-1)*-1e4))
    return np.array(r), E

print("PIT thresholds (expanding, prior-day), FTMO crossed pricing, lag1 entry")
print(f"{'W':>4}{'n':>7}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}"
      f"{'drop-best-10':>14}{'vs 0.109bp':>12}")
print("-"*70)
for W in (3, 4, 5, 6, 8, 10):
    r, E = run(W)
    if len(r) < 50:
        print(f"{W:>4}{len(r):>7}   too few"); continue
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"{W:>4}{len(r):>7}{r.mean():>10.2f}{t:>7.1f}{np.median(r):>9.2f}"
          f"{np.mean(r>0):>6.1%}{np.sort(r)[:-10].mean():>14.2f}{r.mean()/0.109:>11.1f}x")

print("\nthreshold sensitivity at W=5:")
print(f"{'hq':>6}{'lq':>6}{'n':>7}{'mean bp':>10}{'t':>7}{'drop-best-10':>14}")
for hq, lq in ((0.85,0.55),(0.90,0.60),(0.95,0.65),(0.90,0.50),(0.90,0.70)):
    r, E = run(5, hq, lq)
    if len(r) < 50: continue
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"{hq:>6.2f}{lq:>6.2f}{len(r):>7}{r.mean():>10.2f}{t:>7.1f}"
          f"{np.sort(r)[:-10].mean():>14.2f}")
