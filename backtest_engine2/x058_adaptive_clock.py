"""#058 - adaptive hold clocks vs a static 60 bars.

NOT peak detection - the peak of a trade's P&L is only identifiable afterwards. This scales the
HOLD to conditions so it is shorter when the market is moving fast and longer when it is slow.
AFML ch.2: time bars oversample dead hours and undersample busy ones, so a 60-MINUTE hold assumes
every hour contains the same amount of market.

  static     60 bars, always                                       (baseline)
  volume     hold until cumulative volume = trailing median 60-bar volume
  vol        hold until cumulative |return| = trailing median 60-bar sum|return|
  scaled     h = 60 * (trailing median volume / recent volume), clipped to [10, 240]

Targets come from a trailing 30-day median computed on PRIOR bars only, so no level is chosen.
Everything else unchanged: entry trigger+1, skip rollover crossers, CROSSED prices, drift removed.

THE DIAGNOSTIC THAT MATTERS AS MUCH AS THE MEAN: does the hold actually VARY? A clock that returns
58-62 bars every time is a static rule in disguise and the machinery buys nothing.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
H, RT = 60, 0.1325
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
bs = (sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      + sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet"))))
bn = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn[["buy_vol", "sell_vol", "vol"]].join(fm[["bid", "ask", "mid"]], how="inner").dropna()
n = len(J); bid_v, ask_v, mid_v = J.bid.values, J.ask.values, J.mid.values
day_id = np.asarray(J.index.tz_convert("Europe/Athens").normalize().view("int64"))
drift = (np.log(mid_v[-1]) - np.log(mid_v[0])) / n * 1e4

volv = J["vol"].values
absr = np.r_[0.0, np.abs(np.diff(np.log(mid_v))) * 1e4]
# PIT targets: trailing 30-day median of the 60-bar rolling sum, shifted so only past data is used
tgt_vol = pd.Series(volv).rolling(H).sum().rolling(43200, min_periods=5000).median().shift(1).values
tgt_absr = pd.Series(absr).rolling(H).sum().rolling(43200, min_periods=5000).median().shift(1).values
recent_vol = pd.Series(volv).rolling(H).mean().shift(1).values
typ_vol = pd.Series(volv).rolling(43200, min_periods=5000).median().shift(1).values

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

MAXH = 240
def horizon(mode, e):
    if mode == "static":
        return H
    if mode == "scaled":
        if not (np.isfinite(typ_vol[e]) and np.isfinite(recent_vol[e]) and recent_vol[e] > 0):
            return None
        return int(np.clip(H * typ_vol[e] / recent_vol[e], 10, MAXH))
    tgt = tgt_vol[e] if mode == "volume" else tgt_absr[e]
    src = volv if mode == "volume" else absr
    if not np.isfinite(tgt) or tgt <= 0: return None
    c = 0.0
    for k in range(e, min(e + MAXH, n - 1)):
        c += src[k]
        if c >= tgt:
            return k - e + 1
    return MAXH

print(f"{len(E):,} triggers\n")
print(f"  {'clock':<9}{'bp/trade':>10}{'t defl':>8}{'alpha':>9}{'t(a)defl':>10}"
      f"{'win%':>7}{'drop10':>9}{'hold p25':>10}{'med':>6}{'p75':>6}{'n':>8}")
print("-"*95)
for mode in ("static", "volume", "vol", "scaled"):
    r, sd, hh = [], [], []
    for i0, i1, s0 in E:
        e = i0 + 1
        h = horizon(mode, e)
        if h is None: continue
        x = e + h
        if x >= n or day_id[x] != day_id[e]: continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        sd.append(s0); hh.append(h)
    r, sd, hh = np.array(r), np.array(sd), np.array(hh)
    if len(r) < 200: print(f"  {mode:<9}(too few)"); continue
    a = r - sd * drift * hh
    conc = hh.mean() / (n / len(E))
    t = r.mean()/(r.std()/np.sqrt(len(r))); ta = a.mean()/(a.std()/np.sqrt(len(a)))
    print(f"  {mode:<9}{r.mean():>10.3f}{t/np.sqrt(max(conc,1)):>8.1f}{a.mean():>9.3f}"
          f"{ta/np.sqrt(max(conc,1)):>10.1f}{np.mean(r>0):>7.1%}"
          f"{np.sort(r)[:-10].mean():>9.3f}{np.percentile(hh,25):>10.0f}"
          f"{np.median(hh):>6.0f}{np.percentile(hh,75):>6.0f}{len(r):>8,}")
print(f"\nhold p25/med/p75 shows whether the clock ACTUALLY varies. static is 60/60/60 by")
print("construction; a clock returning 58-62 is a static rule in disguise.")
