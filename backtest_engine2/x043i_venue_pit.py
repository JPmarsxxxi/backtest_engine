"""#043i - the venue test, redone with CORRECT clocks.

FTMO MT5 time_msc is stamped in SERVER time (EET/EEST), not UTC. Converting it with utc=True put
every FTMO series 2-3 hours out and produced a fake 'basis' (return corr -0.002, gap +-30bp).
Localising to Europe/Athens - which carries the DST switch, so the offset is +2 in winter and +3
in summer rather than a constant - gives corr 0.86 and a 4.6bp gap.

Now the real question: does the +3.12bp Binance-priced edge survive being filled at FTMO?
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
# the fix: the stamps are Athens wall-clock, not UTC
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
rb, rf = j.close.pct_change() * 1e4, j.mid.pct_change() * 1e4
gap = (j.mid / j.close - 1) * 1e4
print(f"discovery half {j.index.min().date()} -> {j.index.max().date()}   {len(j):,} min")
print(f"BASIS  return corr {rb.corr(rf):+.4f}   gap median {gap.median():+.1f} bp "
      f"(IQR {gap.quantile(.25):+.1f} to {gap.quantile(.75):+.1f})")
print(f"       per-minute gap change sd {gap.diff().std():.2f} bp")
print(f"       FTMO quoted round trip {((j.ask-j.bid)/j.mid*1e4).median():.3f} bp\n")

W, HI, LO = 5, 0.90, 0.60
cum = j.sv.rolling(W, min_periods=W).sum()
a, s = cum.abs().values, np.sign(cum.values)
hi, lo = np.nanquantile(a, HI), np.nanquantile(a, LO)
n = len(j); E, i = [], 0
while i < n:
    if np.isfinite(a[i]) and a[i] >= hi:
        sgn, k = s[i], i
        while k+1 < n and np.isfinite(a[k+1]) and a[k+1] >= lo and s[k+1] == sgn:
            k += 1
        E.append((i, k, sgn)); i = k + 1
    else: i += 1

bc, fmid, fbid, fask = j.close.values, j.mid.values, j.bid.values, j.ask.values
res = {"binance mid (not tradable)": [], "FTMO mid": [], "FTMO crossed (real)": []}
for i0, i1, sg in E:
    e = i0 + 1
    if e >= i1 or i1 >= n: continue
    res["binance mid (not tradable)"].append((bc[i1]/bc[e]-1)*1e4*sg)
    res["FTMO mid"].append((fmid[i1]/fmid[e]-1)*1e4*sg)
    res["FTMO crossed (real)"].append(((fbid[i1]/fask[e]-1)*1e4) if sg > 0
                                      else ((fask[i1]/fbid[e]-1)*-1e4))
print(f"{len(E)} episodes, {len(res['FTMO mid'])} tradable\n")
print(f"  {'pricing':<28}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}{'drop-best-10':>14}")
for k, v in res.items():
    v = np.array(v); t = v.mean()/(v.std()/np.sqrt(len(v)))
    print(f"  {k:<28}{v.mean():>10.2f}{t:>7.1f}{np.median(v):>9.2f}"
          f"{np.mean(v>0):>6.1%}{np.sort(v)[:-10].mean():>14.2f}")
