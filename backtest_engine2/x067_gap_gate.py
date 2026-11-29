"""#067 - gate on the GAP, which is observable live. And ask what the flow signal is still for.

x066: the edge is not a steady lag - 2 of 8 months (gap sd 19.6 and 41.8bp) carry it, six months
average +0.17bp. But the gap is OBSERVABLE IN REAL TIME - we have both prices - so we can trade
only when it is actually open instead of trading everything and hoping.

Three variants, same discovery window, seal respected:
  A  FLOW ONLY      the current rule (baseline)
  B  FLOW + GAP     flow trigger, taken only when the gap is open in the trade's direction
  C  GAP ONLY       no flow at all: when the gap exceeds a threshold, trade the direction that
                    closes it, hold 60
If C ~ B, the flow signal adds nothing and this is purely a basis trade.

PER MONTH throughout, because the concentration is the real question: a gate that raises the mean
but leaves everything in October and March has not made it more robust, only more levered to two
events.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SEAL = pd.Timestamp("2026-05-01", tz="UTC"); H = 60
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
bn = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fm[["bid","ask","mid"]], how="inner").dropna()
J = J[J.index < SEAL]
n = len(J); mid, close = J["mid"].values, J.close.values
bid_v, ask_v = J.bid.values, J.ask.values
gap = (mid/close - 1)*1e4
# PIT detrend: expanding-to-date mean, never using the future
gm = pd.Series(gap, index=J.index).rolling(1440, min_periods=200).mean().values
gd = gap - gm
mon = pd.PeriodIndex(J.index, freq="M")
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

def px(e, x, sg):
    return ((bid_v[x]/ask_v[e]-1)*1e4) if sg > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4)

def report(lab, idx, sgs):
    if len(idx) < 50: print(f"  {lab:<26}(too few: {len(idx)})"); return None
    r = np.array([px(e, e+H, sg) for e, sg in zip(idx, sgs)])
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    mm = pd.Series(r).groupby(pd.PeriodIndex(J.index[idx], freq="M")).mean()
    top2 = mm.abs().nlargest(2).index.tolist()
    ex = pd.Series(r).groupby(pd.PeriodIndex(J.index[idx], freq="M")).mean().drop(top2).mean()
    print(f"  {lab:<26}{r.mean():>9.3f}{t:>7.1f}{len(r):>8,}{np.mean(r>0):>8.1%}"
          f"{(mm>0).sum():>4}/{len(mm)}{ex:>11.3f}")
    return r

print(f"  {'variant':<26}{'bp/trade':>9}{'t':>7}{'n':>8}{'win%':>8}{'mo+':>7}{'ex-top2':>11}")
print("-"*78)
ei = np.array([e for e, _ in E if e+1+H < n]) + 1
es = np.array([sg for e, sg in E if e+1+H < n])
report("A flow only", ei, es)
for thr in (0.5, 1.0, 2.0, 4.0):
    k = np.isfinite(gd[ei]) & ((gd[ei]*es) <= -thr)      # gap open AGAINST FTMO in our direction
    report(f"B flow + gap<=-{thr}", ei[k], es[k])
print()
for thr in (0.5, 1.0, 2.0, 4.0):
    cand = np.where(np.isfinite(gd) & (np.abs(gd) >= thr))[0]
    cand = cand[(cand + H < n) & (cand > 1440)]
    if len(cand) > 40000: cand = cand[::max(1, len(cand)//40000)]
    sgc = -np.sign(gd[cand])                              # trade the direction that CLOSES the gap
    report(f"C gap only >={thr}", cand, sgc)
print("\nmo+ = months positive; ex-top2 = mean of monthly means EXCLUDING the two biggest")
