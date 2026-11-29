"""#052 - exit on the MAGNITUDE of adverse raw flow, not its sign.

x051 tested "raw 1-min flow is negative" and it lost (-0.403 vs -0.368 baseline). That was a
misreading of x050: inside a healthy episode the raw flow is already against the trade 48% of the
time, so a sign rule is a coin flip and fires on noise - median hold collapsed to 2 bars.

What discriminates in x050 is MAGNITUDE:
    last bar inside an episode : mean raw flow +0.024  (48% negative)
    the exit bar               : mean raw flow -0.373  (81.6% negative)
15x apart. So the rule is "adverse flow EXCEEDS a level", not "adverse flow exists".

Two scalings, because the right one is not obvious:
  ABS  - fixed level on the raw imbalance
  Z    - level relative to the flow's own trailing distribution (PIT, 1440-bar), so it adapts

Entry unchanged (5-bar signal crosses PIT 90th band, enter trigger+1). Max hold 60. CROSSED prices.
DECLARED GRID: 2 scalings x 5 levels = 10 cells, plus the baseline. Noise floor ~2.2 at that count.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
RT, MAXH = 0.1325, 60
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
raw = (sv / tv).fillna(0.0)
rsd = raw.rolling(1440, min_periods=200).std().replace(0, np.nan)
rawv, rz = raw.values, (raw / rsd).values          # PIT-scaled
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
print(f"{len(E):,} triggers\n")

def trade(kind, lvl):
    r, hold, ts = [], [], []
    for i0, i1, s0 in E:
        e = i0 + 1
        if e >= n - 2: continue
        x = None
        for k in range(e, min(e + MAXH, n - 1)):
            if kind == "old":
                if not (np.isfinite(av[k]) and np.isfinite(lo[k])
                        and av[k] >= lo[k] and sg[k] == s0):
                    x = k; break
            elif kind == "abs":
                if rawv[k] * s0 <= -lvl: x = k; break
            elif kind == "z":
                if np.isfinite(rz[k]) and rz[k] * s0 <= -lvl: x = k; break
        if x is None: x = min(e + MAXH, n - 1)
        if x <= e: continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        hold.append(x - e); ts.append(J.index[i0])
    return np.array(r), np.array(hold), pd.DatetimeIndex(ts)

print(f"  {'rule':<14}{'bp/trade':>10}{'t':>7}{'win%':>8}{'med hold':>10}"
      f"{'drop10':>9}{'vs cost':>9}{'n':>9}")
print("-"*78)
res = {}
r, h, ts = trade("old", 0); res["old"] = (r, ts)
print(f"  {'old (band)':<14}{r.mean():>10.3f}{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}"
      f"{np.mean(r>0):>8.1%}{np.median(h):>10.0f}{np.sort(r)[:-10].mean():>9.3f}"
      f"{r.mean()/RT:>8.1f}x{len(r):>9,}")
for kind, lvls in (("abs", (0.10, 0.20, 0.30, 0.40, 0.50)),
                   ("z",   (0.5, 1.0, 1.5, 2.0, 2.5))):
    print()
    for lvl in lvls:
        r, h, ts = trade(kind, lvl); res[f"{kind}{lvl}"] = (r, ts)
        if len(r) < 100: continue
        print(f"  {kind+' '+str(lvl):<14}{r.mean():>10.3f}"
              f"{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}{np.mean(r>0):>8.1%}"
              f"{np.median(h):>10.0f}{np.sort(r)[:-10].mean():>9.3f}"
              f"{r.mean()/RT:>8.1f}x{len(r):>9,}")
best = max(res, key=lambda k: res[k][0].mean())
r, ts = res[best]
g = pd.DataFrame({"r": r, "y": ts.year})
print(f"\nbest cell: {best}  {r.mean():+.3f} bp  per-year "
      + "  ".join(f"{y}:{v.mean():+.3f}" for y, v in g.groupby("y").r))
print(f"cost {RT} bp; declared grid 11 cells -> noise floor ~2.2")
