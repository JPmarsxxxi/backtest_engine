"""#043k - PIT thresholds done properly.

x043j took the 0.90 quantile of DAILY MAXIMA of |rolling signed volume|, which is a far higher
level than the 0.90 quantile of all MINUTES - so almost nothing triggered (41 episodes vs ~5,000).
Correct version: for each day, the quantile of every past MINUTE's |cum|, from days strictly
before it. Expanding, PIT, same quantity the original used.
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask) / 2

bs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
b = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
b = b[~b.index.duplicated(keep="first")]
b["sv"] = b.buy_vol - b.sell_vol
j = b.join(fm[["bid","ask","mid"]], how="inner").dropna(subset=["sv","mid"])
cut = j.index.min() + (j.index.max() - j.index.min()) / 2
j = j[j.index <= cut]
fbid, fask, n = j.bid.values, j.ask.values, len(j)
days = pd.Series(pd.DatetimeIndex(j.index).normalize(), index=j.index)
uday = np.array(sorted(days.unique()))

def run(W, hq=0.90, lq=0.60, warm=30):
    a = j.sv.rolling(W, min_periods=W).sum().abs()
    s = np.sign(j.sv.rolling(W, min_periods=W).sum().values)
    av = a.values
    dvals = days.values
    hi = np.full(n, np.nan); lo = np.full(n, np.nan)
    past = []
    for di, d in enumerate(uday):
        m = dvals == d
        if di >= warm and past:
            arr = np.concatenate(past)
            arr = arr[np.isfinite(arr)]
            if len(arr) > 1000:
                hi[m] = np.quantile(arr, hq); lo[m] = np.quantile(arr, lq)
        past.append(av[m])
    E, i = [], 0
    while i < n:
        if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
            sgn, k = s[i], i
            while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                    and av[k+1] >= lo[k+1] and s[k+1] == sgn:
                k += 1
            E.append((i, k, sgn)); i = k + 1
        else: i += 1
    r = []
    for i0, i1, sg in E:
        e = i0 + 1
        if e >= i1 or i1 >= n: continue
        r.append(((fbid[i1]/fask[e]-1)*1e4) if sg > 0 else ((fask[i1]/fbid[e]-1)*-1e4))
    return np.array(r)

print("PIT expanding thresholds | FTMO crossed | lag1 entry | discovery half")
print(f"{'W':>4}{'n':>7}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}"
      f"{'drop-best-10':>14}{'vs cost':>10}")
print("-"*68)
for W in (3,4,5,6,8,10):
    r = run(W)
    if len(r) < 50: print(f"{W:>4}{len(r):>7}   too few"); continue
    print(f"{W:>4}{len(r):>7}{r.mean():>10.2f}{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}"
          f"{np.median(r):>9.2f}{np.mean(r>0):>6.1%}{np.sort(r)[:-10].mean():>14.2f}"
          f"{r.mean()/0.109:>9.1f}x")
print(f"\nthreshold sensitivity at W=5:")
print(f"{'hq':>6}{'lq':>6}{'n':>7}{'mean bp':>10}{'t':>7}{'drop-best-10':>14}")
for hq, lq in ((0.85,0.55),(0.90,0.60),(0.95,0.65),(0.90,0.50),(0.90,0.70),(0.98,0.60)):
    r = run(5, hq, lq)
    if len(r) < 50: continue
    print(f"{hq:>6.2f}{lq:>6.2f}{len(r):>7}{r.mean():>10.2f}"
          f"{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}{np.sort(r)[:-10].mean():>14.2f}")
