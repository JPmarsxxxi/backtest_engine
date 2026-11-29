"""#055 - is the long-hold 'edge' just SHORT BIAS times a falling market?

The strategy is short more often than long. BTC fell hard over the sample. A directional bias times
a trending market accumulates with HOLD LENGTH - which is exactly the pattern we are looking at:
nothing at 1-30 minutes, positive from 60 onward and growing.

So decompose the signed return at each horizon into:
    DRIFT  = (net long/short bias) x (market move over that horizon)
    ALPHA  = what is left after removing it
Also reports the same path for a SIGN-BALANCED subsample (equal longs and shorts), where drift
cancels by construction.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask) / 2
bs = (sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      + sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet"))))
bn = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn[["buy_vol", "sell_vol"]].join(fm[["mid"]], how="inner").dropna()
n = len(J); mid_v = J.mid.values
print(f"price {mid_v[0]:,.0f} -> {mid_v[-1]:,.0f}  "
      f"({(mid_v[-1]/mid_v[0]-1)*100:+.1f}% over {n:,} minutes)")
drift_per_min = (np.log(mid_v[-1]) - np.log(mid_v[0])) / n * 1e4
print(f"market drift: {drift_per_min:+.5f} bp per minute\n")

sv, tv = (J.buy_vol - J.sell_vol), (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = (sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum()).values
av, sg = np.abs(sig), np.sign(sig)
dc = pd.factorize(pd.DatetimeIndex(J.index).floor("D"))[0]
hi = np.full(n, np.nan); lo = np.full(n, np.nan)
for d in range(30, dc.max()+1):
    pr = av[dc < d]; pr = pr[np.isfinite(pr)]
    if len(pr) < 1000: continue
    m = dc == d; hi[m] = np.quantile(pr, .90); lo[m] = np.quantile(pr, .60)
E, i = [], 0
while i < n:
    if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
        s0, k = sg[i], i
        while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                and av[k+1] >= lo[k+1] and sg[k+1] == s0:
            k += 1
        E.append((i, k, s0)); i = k+1
    else: i += 1
sides = np.array([e[2] for e in E])
print(f"{len(E):,} trades: {int((sides>0).sum()):,} long / {int((sides<0).sum()):,} short"
      f"   net bias {sides.mean():+.4f}")

KS = [1, 5, 15, 30, 60, 120, 180, 240, 360, 480, 720, 1440]
print(f"\n{'hold':>6}{'raw signed':>12}{'drift part':>12}{'ALPHA':>10}{'t(alpha)':>10}"
      f"{'balanced':>11}{'t(bal)':>9}{'n':>8}")
print("-"*80)
for k in KS:
    r, sd = [], []
    for i0, i1, s0 in E:
        e, x = i0+1, i0+1+k
        if x >= n: continue
        r.append((np.log(mid_v[x]) - np.log(mid_v[e])) * 1e4 * s0); sd.append(s0)
    r, sd = np.array(r), np.array(sd)
    if len(r) < 100: continue
    dpart = sd.mean() * drift_per_min * k                    # bias x drift over the horizon
    alpha = r - sd * drift_per_min * k                       # remove per-trade drift
    ta = alpha.mean()/(alpha.std()/np.sqrt(len(alpha)))
    nl, ns = int((sd > 0).sum()), int((sd < 0).sum())
    m_ = min(nl, ns)
    idxL = np.where(sd > 0)[0][:m_]; idxS = np.where(sd < 0)[0][:m_]
    bal = np.concatenate([r[idxL], r[idxS]])
    tb = bal.mean()/(bal.std()/np.sqrt(len(bal)))
    print(f"{k:>6}{r.mean():>12.3f}{dpart:>12.3f}{alpha.mean():>10.3f}{ta:>10.1f}"
          f"{bal.mean():>11.3f}{tb:>9.1f}{len(r):>8,}")
print("\nALPHA = signed return minus (side x market drift x horizon)")
print("balanced = equal numbers of longs and shorts, so drift cancels by construction")
