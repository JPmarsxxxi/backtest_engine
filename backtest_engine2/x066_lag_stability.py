"""#066 - three questions about the LAG, now that we know the edge is the basis closing.

Seal respected: FTMO 2026-05-01 onward untouched. Open range 2025-08-14 -> 2026-04-30.

Q1 STABILITY. The lag is a business decision by FTMO's liquidity provider, not a market property.
   Is the entry gap (-1.4332bp) and the gap's size stable month to month, or drifting/closing?
Q2 SIZE. We cannot test our own size without trading. Proxy: does the gap SHRINK when Binance is
   busy - i.e. when more participants could be leaning on it? If the lag is priced out under
   pressure, it should be smallest in the most active hours and largest in the quiet ones.
Q3 THE 60-MINUTE STEP. Measured at 5-min resolution it jumps +0.70 between 55 and 60 against
   ~0.13 per prior step. Measure at 1-MINUTE resolution from 45 to 75 to see whether it is a true
   discontinuity or a fast-but-continuous transition. Also split by entry minute-of-hour: if
   entries at :00 behave differently from :30, it is a clock artifact rather than a hold effect.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SEAL = pd.Timestamp("2026-05-01", tz="UTC")
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol", "vol"])
                for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fm[["mid"]], how="inner").dropna()
J = J[J.index < SEAL]
n = len(J)
mid, close = J["mid"].values, J.close.values
gap = (mid/close - 1) * 1e4
gapd = gap - pd.Series(gap, index=J.index).rolling(1440, min_periods=200).mean().values
print(f"discovery {n:,} min  {J.index.min().date()} -> {J.index.max().date()}\n")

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

ent = np.array([(e[0]+1) for e in E if e[0]+1+60 < n])
sgs = np.array([e[1] for e in E if e[0]+1+60 < n])
ts = J.index[ent]

print("Q1 - STABILITY by month")
print(f"  {'month':<9}{'gap sd':>9}{'entry gap':>12}{'closed':>9}{'P&L bp':>9}{'trades':>8}")
mo = pd.PeriodIndex(ts, freq="M")
for m_ in mo.unique():
    sel = mo == m_
    ge = gapd[ent[sel]]*sgs[sel]; gx = gapd[ent[sel]+60]*sgs[sel]
    pl = (mid[ent[sel]+60]/mid[ent[sel]]-1)*1e4*sgs[sel]
    gsd = np.nanstd(gapd[(pd.PeriodIndex(J.index, freq="M") == m_)])
    print(f"  {str(m_):<9}{gsd:>9.2f}{np.nanmean(ge):>12.3f}"
          f"{np.nanmean(ge)-np.nanmean(gx):>9.3f}{np.nanmean(pl):>9.3f}{int(sel.sum()):>8,}")

print("\nQ2 - is the lag SMALLER when Binance is busy? (proxy for being leaned on)")
volq = pd.qcut(pd.Series(J.vol.values).rolling(60, min_periods=10).mean(), 5,
               labels=False, duplicates="drop").values
print(f"  {'vol quintile':<14}{'|gap| mean':>12}{'gap sd':>9}{'entry gap':>12}{'n':>9}")
for q in range(5):
    sel = volq == q
    esel = volq[ent] == q
    print(f"  q{q:<13}{np.nanmean(np.abs(gapd[sel])):>12.3f}{np.nanstd(gapd[sel]):>9.3f}"
          f"{np.nanmean(gapd[ent[esel]]*sgs[esel]) if esel.sum() else np.nan:>12.3f}"
          f"{int(sel.sum()):>9,}")

print("\nQ3a - the step at 1-MINUTE resolution")
print(f"  {'h':>4}{'FTMO bp':>10}{'delta':>9}   {'h':>4}{'FTMO bp':>10}{'delta':>9}")
zz = ((pd.Series(sig) - pd.Series(sig).rolling(1440, min_periods=200).mean())
      / pd.Series(sig).rolling(1440, min_periods=200).std().replace(0, np.nan)).values
vals = {}
for h in range(45, 76):
    ff = np.r_[mid[h:]/mid[:-h]-1, [np.nan]*h]*1e4
    ok = np.isfinite(zz) & np.isfinite(ff)
    vals[h] = np.polyfit(zz[ok], ff[ok], 1)[0]
ks = list(range(45, 76))
for a_i, b_i in zip(ks[:16], ks[16:] + [None]):
    l = f"  {a_i:>4}{vals[a_i]:>10.4f}{vals[a_i]-vals.get(a_i-1, np.nan):>9.4f}"
    if b_i: l += f"   {b_i:>4}{vals[b_i]:>10.4f}{vals[b_i]-vals[b_i-1]:>9.4f}"
    print(l)

print("\nQ3b - does it depend on the entry MINUTE OF THE HOUR? (clock artifact check)")
moh = pd.DatetimeIndex(ts).minute
print(f"  {'entry min-of-hour':<20}{'P&L at h=60':>14}{'n':>9}")
for lab, sel in (("00-09", (moh < 10)), ("10-19", (moh >= 10) & (moh < 20)),
                 ("20-29", (moh >= 20) & (moh < 30)), ("30-39", (moh >= 30) & (moh < 40)),
                 ("40-49", (moh >= 40) & (moh < 50)), ("50-59", (moh >= 50))):
    pl = (mid[ent[sel]+60]/mid[ent[sel]]-1)*1e4*sgs[sel]
    print(f"  {lab:<20}{np.nanmean(pl):>14.3f}{int(sel.sum()):>9,}")
