"""#053 - fixed holds past 60 minutes. Is h=60 part of a trend or a lone cell?

x048/x052 both landed on h=60 at +0.52bp (t 1.9) while every hold from 1 to 30 minutes is negative
and h=20 is the worst at -0.624. One positive cell between negative neighbours is the shape that
has already fooled this session twice, so the question is whether it continues.

TWO THINGS CHARGED HERE THAT SHORT HOLDS DID NOT NEED:
  SWAP. BTCUSD is -30%/yr BOTH sides, ~8.2bp per rollover (00:00 server time = Europe/Athens).
        At 1-5 minute holds this never binds. At 2-4 hours it does. Charged per rollover crossed.
  OVERLAP. Triggers fire every ~32 min; a 240-min hold overlaps ~7 deep, so the same market move is
        counted many times and the naive t is inflated. Reported both naive and overlap-deflated
        (t / sqrt(average concurrent positions)).
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
RT, SWAP_BP = 0.1325, 8.2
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
n = len(J); bid_v, ask_v = J.bid.values, J.ask.values
# rollover marker: midnight Europe/Athens
ath = J.index.tz_convert("Europe/Athens")
roll_day = np.asarray(ath.normalize().view("int64"))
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
gap = n / len(E)
print(f"{len(E):,} triggers, one every {gap:.0f} minutes\n")

print(f"  {'hold':>6}{'gross bp':>10}{'swap bp':>9}{'net bp':>9}{'naive t':>9}"
      f"{'overlap':>9}{'defl t':>8}{'win%':>7}{'n':>8}")
print("-"*77)
for h in (30, 60, 120, 180, 240, 360, 480):
    r, sw = [], []
    for i0, i1, s0 in E:
        e, x = i0 + 1, i0 + 1 + h
        if x >= n: continue
        g = ((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4)
        nroll = len(np.unique(roll_day[e:x+1])) - 1        # rollovers crossed
        sw.append(nroll * SWAP_BP)
        r.append(g - nroll * SWAP_BP)
    r, sw = np.array(r), np.array(sw)
    if len(r) < 100: continue
    conc = h / gap                                          # avg concurrent positions
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"  {h:>6}{(r+sw).mean():>10.3f}{-sw.mean():>9.3f}{r.mean():>9.3f}"
          f"{t:>9.1f}{conc:>9.1f}{t/np.sqrt(max(conc,1)):>8.1f}"
          f"{np.mean(r>0):>7.1%}{len(r):>8,}")
print(f"\nswap {SWAP_BP} bp per rollover crossed (BTCUSD -30%/yr both sides, Athens midnight)")
print("deflated t = naive t / sqrt(avg concurrent positions) - overlapping trades are not")
print("independent observations. Noise floor for this 7-cell sweep ~1.9 on the DEFLATED t.")
