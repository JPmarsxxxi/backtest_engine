"""#043m - three declared alternative signal representations, then pick on MOTIVATION not score.

The registered signal (raw signed volume) cannot distinguish ONE large buyer from a THOUSAND small
ones - both give the same signed volume. The idea is about the former. Three alternatives, all
computable from what is already on disk:

  A  RAW      sum of signed volume            (the current one - baseline)
  B  IMB      sum of signed volume / total volume - scale-free one-sidedness
  C  BIGTRADE volume-imbalance while COUNT-imbalance stays low - few large prints, the actual
              institutional signature
  D  SIZE     average trade size on the aggressing side vs its own trailing norm

DECLARED CELL COUNT: 4 representations x 6 windows = 24 new cells, on top of ~40 already searched.
The log's table puts the noise floor near 2.5-3.3 for grids of this size, so anything under t~3
means nothing regardless of how it looks.

PIT expanding thresholds, FTMO crossed pricing, lag1 entry, discovery half. METHOD trial.
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid+fm.ask)/2

bs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
b = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
b = b[~b.index.duplicated(keep="first")]
j = b.join(fm[["bid","ask","mid"]], how="inner").dropna(subset=["mid"])
cut = j.index.min() + (j.index.max()-j.index.min())/2
j = j[j.index <= cut]
fbid, fask, n = j.bid.values, j.ask.values, len(j)
dcode = pd.factorize(pd.DatetimeIndex(j.index).floor("D"))[0]; ndays = dcode.max()+1

sv  = (j.buy_vol - j.sell_vol)
tv  = (j.buy_vol + j.sell_vol).replace(0, np.nan)
nb, ns = j.n_buy, j.n_sell
nc  = (nb - ns) / (nb + ns).replace(0, np.nan)          # count imbalance
asz = (j.buy_vol/nb.replace(0,np.nan)) - (j.sell_vol/ns.replace(0,np.nan))  # size skew

def build(kind, W):
    if kind == "RAW":
        return sv.rolling(W, min_periods=W).sum()
    if kind == "IMB":
        return sv.rolling(W, min_periods=W).sum() / tv.rolling(W, min_periods=W).sum()
    if kind == "BIGTRADE":
        # one-sided VOLUME with count NOT correspondingly one-sided => few large prints
        vi = sv.rolling(W, min_periods=W).sum() / tv.rolling(W, min_periods=W).sum()
        ci = nc.rolling(W, min_periods=W).mean()
        return vi - ci
    if kind == "SIZE":
        return asz.rolling(W, min_periods=W).mean()

def run(kind, W, hq=0.90, lq=0.60, warm=30):
    c = build(kind, W)
    av, s = c.abs().values, np.sign(c.values)
    hi = np.full(n, np.nan); lo = np.full(n, np.nan)
    for d in range(warm, ndays):
        pr = av[dcode < d]; pr = pr[np.isfinite(pr)]
        if len(pr) < 1000: continue
        m = dcode == d
        hi[m] = np.quantile(pr, hq); lo[m] = np.quantile(pr, lq)
    E, i = [], 0
    while i < n:
        if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
            sg, k = s[i], i
            while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                    and av[k+1] >= lo[k+1] and s[k+1] == sg:
                k += 1
            E.append((i,k,sg)); i = k+1
        else: i += 1
    r = []
    for i0,i1,sg in E:
        e = i0+1
        if e >= i1 or i1 >= n: continue
        r.append(((fbid[i1]/fask[e]-1)*1e4) if sg>0 else ((fask[i1]/fbid[e]-1)*-1e4))
    return np.array(r)

print("PIT thresholds | FTMO crossed | lag1 | discovery half | 24 declared cells")
print(f"{'signal':<10}{'W':>4}{'n':>7}{'mean bp':>10}{'t':>7}{'median':>9}{'win%':>7}"
      f"{'drop10':>9}{'vs cost':>9}")
print("-"*72)
for kind in ("RAW","IMB","BIGTRADE","SIZE"):
    for W in (3,5,10):
        r = run(kind, W)
        if len(r) < 50:
            print(f"{kind:<10}{W:>4}{len(r):>7}   too few"); continue
        print(f"{kind:<10}{W:>4}{len(r):>7}{r.mean():>10.2f}"
              f"{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}{np.median(r):>9.2f}"
              f"{np.mean(r>0):>6.1%}{np.sort(r)[:-10].mean():>9.2f}{r.mean()/0.109:>8.1f}x")
    print()
