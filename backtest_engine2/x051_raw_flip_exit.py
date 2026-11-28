"""#051 - exit on the RAW 1-min flow flipping, instead of the 5-bar signal falling below a band.

#050 measured why the old exit hurts: at the exit bar the 5-bar signal is still +0.133 (favourable,
only 6.2% negative) while the RAW 1-min flow is already -0.373 and against the trade 81.6% of the
time. Split by that, the exit bar is -2.618bp when raw flow has flipped and +0.624bp when it has
not. The smoothed rule cannot tell those apart.

So: keep the ENTRY unchanged (5-bar signal crosses the PIT 90th band), change only the EXIT.
Variants, all using information available at the bar they act on:
   old      5-bar signal falls below the PIT 60th band          (baseline)
   flip1    raw 1-min flow is against the trade for 1 bar
   flip2    ... for 2 consecutive bars
   flipsum  rolling 2-bar raw flow turns against the trade
plus a max-hold so no variant can run forever.

CONSISTENCY: the signal is built the SAME way as x043-x049 - volume-weighted sum(sv)/sum(tv) - not
x050's plain mean of ratios, which is why x050 found 14,350 episodes where the others find 15,708.
Priced CROSSED on FTMO, lag=1 entry (enter one bar after trigger), all triggers, no filters.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
RT = 0.1325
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
sv, tv = (J.buy_vol - J.sell_vol), (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = (sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum()).values
raw = (sv / tv).fillna(0.0).values                      # per-minute imbalance
raw2 = pd.Series(raw).rolling(2, min_periods=2).mean().values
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
print(f"{n:,} minutes, {len(E):,} triggers, entry = trigger+1, priced CROSSED\n")

MAXH = 60
def trade(rule):
    r, hold, ts = [], [], []
    for i0, i1, s0 in E:
        e = i0 + 1
        if e >= n - 2: continue
        x = None
        for k in range(e, min(e + MAXH, n - 1)):
            if rule == "old":
                if not (np.isfinite(av[k]) and np.isfinite(lo[k])
                        and av[k] >= lo[k] and sg[k] == s0):
                    x = k; break
            elif rule == "flip1":
                if raw[k] * s0 < 0: x = k; break
            elif rule == "flip2":
                if raw[k] * s0 < 0 and raw[k-1] * s0 < 0: x = k; break
            elif rule == "flipsum":
                if np.isfinite(raw2[k]) and raw2[k] * s0 < 0: x = k; break
        if x is None: x = min(e + MAXH, n - 1)
        if x <= e: continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        hold.append(x - e); ts.append(J.index[i0])
    return np.array(r), np.array(hold), pd.DatetimeIndex(ts)

print(f"  {'exit rule':<10}{'bp/trade':>10}{'t':>7}{'win%':>8}{'med hold':>10}"
      f"{'drop10':>9}{'vs cost':>9}{'n':>9}")
print("-"*74)
out = {}
for rule in ("old", "flip1", "flip2", "flipsum"):
    r, h, ts = trade(rule)
    out[rule] = (r, ts)
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"  {rule:<10}{r.mean():>10.3f}{t:>7.1f}{np.mean(r>0):>8.1%}"
          f"{np.median(h):>10.0f}{np.sort(r)[:-10].mean():>9.3f}"
          f"{r.mean()/RT:>8.1f}x{len(r):>9,}")

print("\nper-year:")
for rule in ("old", "flip1", "flip2", "flipsum"):
    r, ts = out[rule]
    g = pd.DataFrame({"r": r, "y": ts.year})
    print(f"  {rule:<10}" + "  ".join(f"{y}:{v.mean():+.3f}" for y, v in g.groupby("y").r))
print(f"\ncost {RT} bp round trip; noise floor for a 4-cell comparison ~1.7")
