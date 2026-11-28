"""#050 - WHAT actually happens on the exit bar? I asserted "we exit into opposing flow" without
measuring it. Two competing explanations:

 (A) FLOW REVERSES. The episode ends because flow flipped sign. Flow correlates +0.42 with the
     same-bar return, so a reversed flow drags price against the position. Testable: is the
     imbalance at the exit bar NEGATIVE when signed with the trade?

 (B) SELECTION. The rule is "continue while |flow| >= band, stop when it fails". The stopping bar
     is BY CONSTRUCTION the first bar where the favourable pattern broke. Any rule of that shape
     selects its stopping bar as an adverse one, whether or not flow actually reverses. Under this
     explanation flow could still be mildly FAVOURABLE at the exit and the bar still loses.

These predict different things, so the imbalance at the exit bar separates them.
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
J = bn[["buy_vol", "sell_vol"]].join(fm[["mid"]], how="inner").dropna()
n = len(J); mid = J["mid"].values
raw = ((J.buy_vol - J.sell_vol) / (J.buy_vol + J.sell_vol).replace(0, np.nan)).fillna(0.0).values
sig = pd.Series(raw).rolling(5, min_periods=5).sum().values / \
      pd.Series(np.abs(raw)*0+1).rolling(5, min_periods=5).sum().values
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
print(f"{len(E):,} episodes\n")

rows = []
for i0, i1, s0 in E:
    if i1+2 >= n: continue
    rows.append(dict(
        sig_last = sig[i1] * s0,                       # 5-bar signal, last in-episode bar
        sig_exit = sig[i1+1] * s0,                     # 5-bar signal, exit bar
        raw_last = raw[i1] * s0,                       # RAW 1-min flow, last in-episode bar
        raw_exit = raw[i1+1] * s0,                     # RAW 1-min flow, exit bar
        ret_exit = (mid[i1+1]/mid[i1]-1)*1e4*s0,
        band_lo  = lo[i1+1]))
T = pd.DataFrame(rows).dropna()
print("signed WITH the trade: positive = still favourable, negative = against us")
print(f"  {'quantity':<40}{'mean':>10}{'median':>10}{'% < 0':>9}")
for c, lab in (("sig_last","5-bar signal, last bar IN episode"),
               ("sig_exit","5-bar signal, EXIT bar"),
               ("raw_last","raw 1-min flow, last bar IN episode"),
               ("raw_exit","raw 1-min flow, EXIT bar"),
               ("ret_exit","price move on the EXIT bar (bp)")):
    print(f"  {lab:<40}{T[c].mean():>10.4f}{T[c].median():>10.4f}{np.mean(T[c]<0):>8.1%}")

print(f"\n  (A) flow REVERSED?  share of exits where the RAW flow is against us: "
      f"{np.mean(T.raw_exit < 0):.1%}")
print(f"  (B) still favourable but below band? share where raw flow is WITH us "
      f"but 5-bar signal fell under the band: {np.mean((T.raw_exit>0)):.1%}")
print(f"\n  exit-bar return when raw flow AGAINST us : {T[T.raw_exit<0].ret_exit.mean():+.3f} bp"
      f"  (n {int((T.raw_exit<0).sum()):,})")
print(f"  exit-bar return when raw flow WITH us    : {T[T.raw_exit>0].ret_exit.mean():+.3f} bp"
      f"  (n {int((T.raw_exit>0).sum()):,})")
print(f"\n  -> if the WITH-us group ALSO loses, the cause is (B) selection, not (A) reversal")
