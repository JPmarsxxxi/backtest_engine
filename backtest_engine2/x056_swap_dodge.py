"""#056 - hold 60 minutes, dodge the rollover rather than pay it.

x055: drift-adjusted alpha is a flat shelf +0.606 / +0.620 / +0.614 at 60 / 120 / 180 minutes, then
decays. Statistics are strongest at the LEFT EDGE (t 2.2 at h=60, overlap ~1.9 -> deflated ~1.6),
because variance grows with horizon while alpha does not. So h=60 is the cell to work with.

x053 charged swap as an average (-0.371bp at h=60) - but swap is only paid if the position is OPEN
at the broker's rollover (Athens midnight), which ~4.5% of 60-minute holds are. Two ways to avoid it:
  SKIP      do not open a trade whose 60-minute hold would span the rollover
  TRUNCATE  open it, but close early at the rollover minute
TRUNCATE keeps more trades; SKIP keeps cleaner ones. Both are decided at ENTRY from the clock alone.

Everything CROSSED (buy ask / sell bid), entry = trigger+1, drift-adjusted alpha reported alongside
raw, and t deflated for overlap.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
H, RT, SWAP = 60, 0.1325, 8.2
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
ath = J.index.tz_convert("Europe/Athens")
day_id = np.asarray(ath.normalize().view("int64"))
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

def px_ret(e, x, s0):
    return ((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4)

def run(mode):
    r, sd, hold = [], [], []
    for i0, i1, s0 in E:
        e = i0 + 1; x = e + H
        if x >= n: continue
        crosses = day_id[x] != day_id[e]
        if mode == "pay":
            v = px_ret(e, x, s0) - (SWAP if crosses else 0.0); hold.append(H)
        elif mode == "skip":
            if crosses: continue
            v = px_ret(e, x, s0); hold.append(H)
        else:                                        # truncate at the rollover minute
            if crosses:
                j = e + int(np.argmax(day_id[e:x+1] != day_id[e])) - 1
                if j <= e: continue
                v = px_ret(e, j, s0); hold.append(j - e)
            else:
                v = px_ret(e, x, s0); hold.append(H)
        r.append(v); sd.append(s0)
    r, sd, hold = np.array(r), np.array(sd), np.array(hold)
    alpha = r - sd * drift * np.array(hold)
    conc = np.mean(hold) / (n / len(E))
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    ta = alpha.mean()/(alpha.std()/np.sqrt(len(alpha)))
    return dict(r=r, mean=r.mean(), t=t, tdef=t/np.sqrt(max(conc,1)),
                a=alpha.mean(), ta=ta, tadef=ta/np.sqrt(max(conc,1)),
                n=len(r), win=np.mean(r>0), hold=np.mean(hold),
                drop10=np.sort(r)[:-10].mean())

print(f"h={H}, {len(E):,} triggers, market drift {drift:+.5f} bp/min\n")
print(f"  {'mode':<10}{'bp/trade':>10}{'t':>7}{'t defl':>8}{'alpha':>9}{'t(a) defl':>11}"
      f"{'win%':>7}{'drop10':>9}{'avg hold':>10}{'n':>8}")
print("-"*90)
for mode, lab in (("pay", "pay swap"), ("skip", "skip crossers"), ("trunc", "truncate")):
    d_ = run(mode)
    print(f"  {lab:<10}{d_['mean']:>10.3f}{d_['t']:>7.1f}{d_['tdef']:>8.1f}"
          f"{d_['a']:>9.3f}{d_['tadef']:>11.1f}{d_['win']:>7.1%}"
          f"{d_['drop10']:>9.3f}{d_['hold']:>10.1f}{d_['n']:>8,}")
print(f"\ncost {RT} bp round trip already inside the crossed prices; swap {SWAP} bp per rollover")
print("t defl = t / sqrt(avg concurrent positions). Noise floor ~1.7 for a 3-cell comparison.")
