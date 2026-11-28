"""#043h - THE VENUE TEST. Trigger on Binance flow, fill at FTMO prices.

The signal needs Binance (FTMO's feed is quote-only - volume, last and aggressor flags all 0%).
The execution happens on FTMO's BTCUSD CFD. Nothing about that gap has been measured.

Three P&L columns, same episodes, same entries:
  binance mid   what x043g measured (+3.12bp at lag1) - not tradable, wrong venue
  FTMO mid      same trade priced on FTMO's mid - isolates the BASIS
  FTMO crossed  buy the ask, sell the bid - what you would actually get

Entry lag1 (one bar after the trigger), exit when the rolling sum drops below the low threshold or
flips sign. Discovery half only. METHOD trial.
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

# ---- FTMO 1s -> 1min ----
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
fm = f.resample("1min").last().dropna()
fm["mid"] = (fm.bid + fm.ask) / 2
print(f"FTMO BTCUSD: {len(fm):,} minutes  {fm.index.min()} -> {fm.index.max()}")

# ---- Binance flow ----
bs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
b = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
b = b[~b.index.duplicated(keep="first")]
b["sv"] = b.buy_vol - b.sell_vol
print(f"Binance:     {len(b):,} minutes  {b.index.min()} -> {b.index.max()}")

j = b.join(fm[["bid", "ask", "mid"]], how="inner").dropna(subset=["sv", "mid"])
cut = j.index.min() + (j.index.max() - j.index.min()) / 2
j = j[j.index <= cut]
print(f"joined, discovery half: {len(j):,} minutes  {j.index.min().date()} -> {j.index.max().date()}\n")

# ---- basis ----
rb = (j.close.pct_change() * 1e4)
rf = (j.mid.pct_change() * 1e4)
print("BASIS")
print(f"  corr(1-min returns, Binance vs FTMO): {rb.corr(rf):+.4f}")
gap = (j.mid / j.close - 1) * 1e4
print(f"  price gap FTMO vs Binance: median {gap.median():+.1f} bp, "
      f"IQR {gap.quantile(.25):+.1f} to {gap.quantile(.75):+.1f}")
print(f"  gap CHANGE per minute: sd {gap.diff().std():.2f} bp   "
      f"(this is the noise added to every trade)")
print(f"  FTMO round trip from quotes: {((j.ask-j.bid)/j.mid*1e4).median():.3f} bp\n")

# ---- episodes on Binance flow ----
W, HI, LO = 5, 0.90, 0.60
cum = j.sv.rolling(W, min_periods=W).sum()
a, s = cum.abs().values, np.sign(cum.values)
hi, lo = np.nanquantile(a, HI), np.nanquantile(a, LO)
n = len(j)
E, i = [], 0
while i < n:
    if np.isfinite(a[i]) and a[i] >= hi:
        sgn, k = s[i], i
        while k+1 < n and np.isfinite(a[k+1]) and a[k+1] >= lo and s[k+1] == sgn:
            k += 1
        E.append((i, k, sgn)); i = k + 1
    else:
        i += 1

bc, fmid, fbid, fask = j.close.values, j.mid.values, j.bid.values, j.ask.values
res = {"binance mid": [], "FTMO mid": [], "FTMO crossed": []}
for i0, i1, sg in E:
    e = i0 + 1
    if e >= i1 or i1 >= n:
        continue
    res["binance mid"].append((bc[i1] / bc[e] - 1) * 1e4 * sg)
    res["FTMO mid"].append((fmid[i1] / fmid[e] - 1) * 1e4 * sg)
    if sg > 0:            # long: buy ask, sell bid
        res["FTMO crossed"].append((fbid[i1] / fask[e] - 1) * 1e4)
    else:                 # short: sell bid, buy ask
        res["FTMO crossed"].append((fask[i1] / fbid[e] - 1) * -1e4)

print(f"{len(E)} episodes, {len(res['FTMO mid'])} tradable\n")
print(f"  {'pricing':<16}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}{'drop-best-10':>14}")
for k, v in res.items():
    v = np.array(v)
    t = v.mean() / (v.std() / np.sqrt(len(v)))
    print(f"  {k:<16}{v.mean():>10.2f}{t:>7.1f}{np.median(v):>9.2f}"
          f"{np.mean(v>0):>6.1%}{np.sort(v)[:-10].mean():>14.2f}")
