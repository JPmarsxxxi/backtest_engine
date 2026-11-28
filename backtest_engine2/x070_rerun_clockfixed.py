"""#070 - re-run the flow strategy on the CLOCK-FIXED series. Discovery only (< 2026-05-01).

x069 replaced the assumed Europe/Athens DST with a per-week empirically-measured server offset.
The basis collapses from 16.08bp sd to 1.99, and the two months that carried every previous
"gap edge" normalise. Everything measured on the old series needs re-deriving:

  the flow strategy's +1.076 bp/round trip (Cell 4 v2, engine)
  Test 1's finding that 99.7% of that P&L was the gap closing
  the 60-minute shelf
"""
import sys, glob, os, time
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")
import numpy as np, pandas as pd

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SEAL = pd.Timestamp("2026-05-01", tz="UTC"); H = 60
fx = pd.read_parquet(os.path.join(D, "ftmo_btcusd_1m_clockfixed.parquet"))
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fx[["bid","ask","mid"]], how="inner").dropna()
J = J[J.index < SEAL]
n = len(J); mid, close = J["mid"].values, J.close.values
bid_v, ask_v = J.bid.values, J.ask.values
gap = (J["mid"]/J.close - 1)*1e4
gd = (gap - gap.rolling(1440, min_periods=200).mean()).values
print(f"clock-fixed discovery: {n:,} min  {J.index.min().date()} -> {J.index.max().date()}")
print(f"basis sd {np.nanstd(gd):.2f} bp\n")

sv, tv = (J.buy_vol - J.sell_vol), (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = (sv.rolling(5, min_periods=5).sum()/tv.rolling(5, min_periods=5).sum()).values
a_, s_ = np.abs(sig), np.sign(sig)
dc = pd.factorize(pd.DatetimeIndex(J.index).floor("D"))[0]
hi = np.full(n, np.nan); lo = np.full(n, np.nan)
for d in range(30, dc.max()+1):
    pr = a_[dc < d]; pr = pr[np.isfinite(pr)]
    if len(pr) < 1000: continue
    m = dc == d; hi[m] = np.quantile(pr, .90); lo[m] = np.quantile(pr, .60)
E, i = [], 0
while i < n:
    if np.isfinite(a_[i]) and np.isfinite(hi[i]) and a_[i] >= hi[i]:
        sg0, k = s_[i], i
        while k+1 < n and np.isfinite(a_[k+1]) and np.isfinite(lo[k+1]) \
                and a_[k+1] >= lo[k+1] and s_[k+1] == sg0:
            k += 1
        E.append((i, sg0)); i = k+1
    else: i += 1
ei = np.array([e+1 for e, _ in E if e+1+H < n]); es = np.array([g for e, g in E if e+1+H < n])
print(f"{len(ei):,} triggers  (Athens-clock version found 9,466)")

r = np.array([((bid_v[e+H]/ask_v[e]-1)*1e4) if g > 0 else ((ask_v[e+H]/bid_v[e]-1)*-1e4)
              for e, g in zip(ei, es)])
pl_mid = np.array([(mid[e+H]/mid[e]-1)*1e4*g for e, g in zip(ei, es)])
ge, gx = gd[ei]*es, gd[ei+H]*es
print(f"\nA. THE TRADE, clock-fixed")
print(f"   crossed bp/trade {r.mean():+8.3f}   t {r.mean()/(r.std()/np.sqrt(len(r))):+6.1f}"
      f"   win {np.mean(r>0):.1%}")
print(f"   on mids          {pl_mid.mean():+8.3f}")
print(f"   (Athens version: +1.336 on mids, engine net +1.076)")
print(f"\nB. TEST 1 REDONE - how much is the basis now?")
print(f"   gap at entry {np.nanmean(ge):+8.4f}   at exit {np.nanmean(gx):+8.4f}"
      f"   closed {np.nanmean(ge)-np.nanmean(gx):+8.4f}")
print(f"   share of mid P&L explained by the gap move: "
      f"{(np.nanmean(ge)-np.nanmean(gx))/pl_mid.mean():.1%}   (was -99.7%)")
print(f"\nC. THE 60-MINUTE SHELF, clock-fixed")
zz = ((pd.Series(sig) - pd.Series(sig).rolling(1440, min_periods=200).mean())
      / pd.Series(sig).rolling(1440, min_periods=200).std().replace(0, np.nan)).values
print(f"   {'h':>5}{'-> Binance':>13}{'-> FTMO':>11}{'diff':>9}")
for h in (5, 15, 30, 45, 55, 60, 65, 90):
    fb = np.r_[close[h:]/close[:-h]-1, [np.nan]*h]*1e4
    ff = np.r_[mid[h:]/mid[:-h]-1, [np.nan]*h]*1e4
    ok = np.isfinite(zz) & np.isfinite(fb) & np.isfinite(ff)
    bb = np.polyfit(zz[ok], fb[ok], 1)[0]; fv = np.polyfit(zz[ok], ff[ok], 1)[0]
    print(f"   {h:>5}{bb:>13.4f}{fv:>11.4f}{fv-bb:>9.4f}")
print(f"\nD. BY MONTH (crossed)")
mo = pd.PeriodIndex(J.index[ei], freq="M")
for m_ in mo.unique():
    s = mo == m_
    print(f"   {str(m_):<9}{r[s].mean():>9.3f}  n {int(s.sum()):>6,}")
