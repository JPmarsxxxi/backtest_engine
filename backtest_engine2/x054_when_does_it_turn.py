"""#054 - WHEN does the move happen? Two readings, both measured.

Every hold from 1 to 30 minutes is negative; 60 and beyond are positive gross. So something turns
between minute 30 and minute 60, and it has never been measured - x048 jumped 30 -> 60 with nothing
in between.

  (1) WITHIN THE HOLD: cumulative gross return from entry, minute by minute, averaged over trades.
      Shows exactly where it crosses from negative to positive.
  (2) TIME OF DAY: is the h=60 result spread across the clock, or concentrated in a few hours?
      A result living in 2 of 24 hours is a different object from one spread evenly.

Gross (no swap), CROSSED prices, entry = trigger+1, all 15,708 triggers.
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
J = bn[["buy_vol", "sell_vol"]].join(fm[["bid", "ask", "mid"]], how="inner").dropna()
n = len(J); bid_v, ask_v, mid_v = J.bid.values, J.ask.values, J.mid.values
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

MAXK = 90
paths, hours = [], []
for i0, i1, s0 in E:
    e = i0 + 1
    if e + MAXK >= n: continue
    paths.append((mid_v[e:e+MAXK+1] / mid_v[e] - 1) * 1e4 * s0)
    hours.append(J.index[e].hour)
P = np.vstack(paths); hours = np.array(hours)
mean = P.mean(axis=0)
se = P.std(axis=0) / np.sqrt(len(P))
print(f"{len(P):,} trades\n")
print("(1) CUMULATIVE GROSS from entry, by minute held (mid-to-mid, no spread)")
print(f"  {'minute':>7}{'cum bp':>9}{'t':>7}   {'minute':>7}{'cum bp':>9}{'t':>7}")
ks = [1,2,3,5,8,10,15,20,25,30,35,40,45,50,55,60,70,80,90]
for a_, b_ in zip(ks[:len(ks)//2+1], ks[len(ks)//2+1:] + [None]):
    l = f"  {a_:>7}{mean[a_]:>9.3f}{mean[a_]/se[a_]:>7.1f}"
    if b_: l += f"   {b_:>7}{mean[b_]:>9.3f}{mean[b_]/se[b_]:>7.1f}"
    print(l)
cross = next((k for k in range(1, MAXK+1) if mean[k] > 0), None)
print(f"\n  first minute the cumulative move turns POSITIVE: {cross}")
print(f"  minimum at minute {int(np.argmin(mean[1:]))+1} ({mean[1:].min():.3f} bp)")

print("\n(2) BY HOUR OF ENTRY (UTC), gross at h=60, spread charged")
r60 = []
for idx, (i0, i1, s0) in enumerate([e_ for e_ in E if e_[0]+1+60 < n]):
    e, x = i0+1, i0+1+60
    r60.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
r60 = np.array(r60); h60 = np.array([J.index[e_[0]+1].hour for e_ in E if e_[0]+1+60 < n])
print(f"  {'hour':>5}{'bp':>9}{'t':>7}{'n':>7}   {'hour':>5}{'bp':>9}{'t':>7}{'n':>7}")
for a_ in range(12):
    line = ""
    for hh in (a_, a_+12):
        m = h60 == hh
        if m.sum() < 30: line += f"  {hh:>5}{'-':>9}{'-':>7}{m.sum():>7}"; continue
        v = r60[m]
        line += f"  {hh:>5}{v.mean():>9.3f}{v.mean()/(v.std()/np.sqrt(len(v))):>7.1f}{len(v):>7,}"
    print(line)
pos = sum(1 for hh in range(24) if (h60==hh).sum()>30 and r60[h60==hh].mean()>0)
print(f"\n  hours positive: {pos} of 24")
