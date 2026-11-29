"""#057 - does it travel? Same rule, ETHUSD, nothing re-tuned.

x056 on BTCUSD: h=60 hold, skip rollover-crossers, +0.585 bp/trade (4.4x cost), alpha +0.522,
deflated t 1.5, win 49.5%, drop-best-10 +0.398.

TRAVEL IS THE CHEAPEST REAL TEST WE HAVE - it costs no new parameter and no new sample of the same
instrument. Every setting is carried over UNCHANGED: 5-bar volume-weighted imbalance, PIT expanding
90th/60th bands with a 30-day warm-up, enter trigger+1, hold 60, skip crossers, CROSSED prices.
Nothing is refitted for ETH. If it only works after retuning, that is not travel.

ETHUSD's measured FTMO round trip is 3.17 bp against BTCUSD's 0.1325 - 24x wider - so the same
gross edge would need to be 24x larger to clear the same multiple. Reported against BOTH instruments'
own costs so the comparison is like for like.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
H, SWAP = 60, 8.2
RT = {"BTCUSD": 0.1325, "ETHUSD": 3.17}

def load(ft_sym, bn_sym):
    fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", f"{ft_sym}_*.parquet")))
    f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
    f = f[~f.index.duplicated(keep="last")]
    f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                                   ambiguous="NaT", nonexistent="NaT")
    f = f[f.index.notna()].tz_convert("UTC")
    fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
    parts = []
    for sub in (f"binance_{bn_sym.lower()}_monthly", f"binance_{bn_sym.lower()}_1m"):
        for x in sorted(glob.glob(os.path.join(D, sub, "*.parquet"))):
            if os.path.getsize(x) > 2000: parts.append(pd.read_parquet(x))
    bn = pd.concat(parts).sort_index(); bn = bn[~bn.index.duplicated(keep="first")]
    return bn[["buy_vol", "sell_vol"]].join(fm[["bid", "ask", "mid"]], how="inner").dropna()

def run(sym, J):
    n = len(J); bid_v, ask_v, mid_v = J.bid.values, J.ask.values, J.mid.values
    day_id = np.asarray(J.index.tz_convert("Europe/Athens").normalize().view("int64"))
    drift = (np.log(mid_v[-1]) - np.log(mid_v[0])) / n * 1e4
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
    r, rm, sd = [], [], []
    for i0, i1, s0 in E:
        e = i0 + 1; x = e + H
        if x >= n or day_id[x] != day_id[e]: continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        rm.append((mid_v[x]/mid_v[e]-1)*1e4*s0)          # MID: does the SIGNAL travel?
        sd.append(s0)
    r, rm, sd = np.array(r), np.array(rm), np.array(sd)
    alpha = r - sd * drift * H
    conc = H / (n / max(len(E), 1))
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    ta = alpha.mean()/(alpha.std()/np.sqrt(len(alpha)))
    return dict(mid=rm.mean(), tmid=rm.mean()/(rm.std()/np.sqrt(len(rm)))/np.sqrt(max(conc,1)), px0=mid_v[0], px1=mid_v[-1], n_min=n, trig=len(E), n=len(r),
                mean=r.mean(), t=t, tdef=t/np.sqrt(max(conc,1)),
                a=alpha.mean(), tadef=ta/np.sqrt(max(conc,1)),
                win=np.mean(r>0), drop10=np.sort(r)[:-10].mean(),
                bias=sd.mean(), drift=drift)

print(f"{'':<9}{'trades':>9}{'MID bp':>9}{'t defl':>8}   {'spread':>8}{'CROSSED bp':>12}"
      f"{'t defl':>8}{'win%':>7}{'vs cost':>9}")
print("-"*82)
for ft, bnm in (("BTCUSD", "BTCUSDT"), ("ETHUSD", "ETHUSDT")):
    J = load(ft, bnm)
    d_ = run(ft, J)
    print(f"{ft:<9}{d_['n']:>9,}{d_['mid']:>9.3f}{d_['tmid']:>8.1f}   {RT[ft]:>8.3f}"
          f"{d_['mean']:>12.3f}{d_['tdef']:>8.1f}{d_['win']:>7.1%}"
          f"{d_['mean']/RT[ft]:>8.1f}x")
print("\nnothing retuned for ETH: same window, same bands, same hold, same dodge.")
print("vs cost uses each instrument's OWN measured FTMO round trip (BTC 0.1325, ETH 3.17).")
