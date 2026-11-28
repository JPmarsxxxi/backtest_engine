"""#048 - fixed-horizon exits. No look-ahead anywhere, and no flow in the exit rule.

WHY THIS SHAPE. #047 established the flow-driven move is ~90% PERMANENT (2.543bp per 1sd, only
0.10bp of decay over 5 minutes) - so the -1.461bp bar after an episode ends is NOT our own impact
unwinding; decay explains <=7% of it. What remains is consistent with the exit CONDITION selecting
the adverse bar: we exit when flow reverses, flow moves price contemporaneously at +0.42, so the
bar we are forced to hold is by construction a bar where flow went against us.

A fixed horizon does not reference flow, so it cannot select for that bar. Enter one bar after the
trigger, hold exactly h bars, out. Nothing needs the future; the exit is known at entry.

Priced CROSSED on FTMO (buy ask / sell bid), all triggers, no minimum-length filter, no cohort
selection. Both lag conventions reported since that is still unsettled.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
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
n = len(J)
bid_v, ask_v = J.bid.values, J.ask.values
sv = J.buy_vol - J.sell_vol
tv = (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum()
av, sg = sig.abs().values, np.sign(sig.values)

# PIT expanding bands, prior days only, 30-day warm-up
dcode = pd.factorize(pd.DatetimeIndex(J.index).floor("D"))[0]
hi = np.full(n, np.nan); lo = np.full(n, np.nan)
for d in range(30, dcode.max() + 1):
    pr = av[dcode < d]; pr = pr[np.isfinite(pr)]
    if len(pr) < 1000: continue
    m = dcode == d
    hi[m] = np.quantile(pr, .90); lo[m] = np.quantile(pr, .60)

E, i = [], 0
while i < n:
    if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
        s0, k = sg[i], i
        while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                and av[k+1] >= lo[k+1] and sg[k+1] == s0:
            k += 1
        E.append((i, k, s0)); i = k + 1
    else:
        i += 1
print(f"{n:,} minutes, {len(E):,} triggers  {J.index.min().date()} -> {J.index.max().date()}")
RT = 0.1325

def run(entry_off, h):
    r, ts = [], []
    for i0, i1, s0 in E:
        e, x = i0 + entry_off, i0 + entry_off + h
        if x >= n: continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        ts.append(J.index[i0])
    return np.array(r), pd.DatetimeIndex(ts)

for entry_off, lab in ((1, "lag=1 (enter one bar after trigger)"),
                       (0, "lag=0 (enter on the trigger bar)")):
    print(f"\n{lab}")
    print(f"  {'hold h':>7}{'bp/trade':>10}{'t':>7}{'win%':>8}{'drop10':>9}"
          f"{'vs cost':>9}{'n':>9}")
    for h in (1, 2, 3, 5, 8, 10, 15, 20, 30, 60):
        r, ts = run(entry_off, h)
        if len(r) < 100: continue
        t = r.mean()/(r.std()/np.sqrt(len(r)))
        print(f"  {h:>7}{r.mean():>10.3f}{t:>7.1f}{np.mean(r>0):>8.1%}"
              f"{np.sort(r)[:-10].mean():>9.3f}{r.mean()/RT:>8.1f}x{len(r):>9,}")

# per-year stability for the best-looking cell, WITHOUT choosing it on the strength of that look
print("\nper-year, h=1 and h=5, lag=1 (reported for both regardless of which looked better)")
for h in (1, 5):
    r, ts = run(1, h)
    g = pd.DataFrame({"r": r, "y": ts.year})
    row = "  ".join(f"{y}:{v.mean():+.2f}" for y, v in g.groupby("y").r)
    print(f"  h={h}: {row}")
print(f"\ncost = {RT} bp measured round trip; noise floor for a 20-cell sweep ~2.5")
