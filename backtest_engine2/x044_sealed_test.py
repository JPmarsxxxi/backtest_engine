"""#044 - SEALED HALF TEST. Pre-registered before the second half was opened.

LEDGER: ALPHA trial. K += 2 (two variants, highly correlated - effective K nearer 1).

=========================== PRE-REGISTRATION (written before running) ===========================
SIGNAL   Binance BTCUSDT aggressive-trade flow, 1-min bars, rolling W=5 sum.
           A  RAW = sum(buy_vol - sell_vol)
           B  IMB = sum(buy_vol - sell_vol) / sum(buy_vol + sell_vol)
TRIGGER  |signal| >= expanding 90th percentile of all PRIOR minutes (>=30-day warm-up).
CONTINUE while |signal| >= expanding 60th percentile with unchanged sign.
ENTRY    one bar after trigger, in the flow's direction.
EXIT     when the continue-condition fails.
PRICING  FTMO BTCUSD. Long: buy ask, sell bid. Short: sell bid, buy ask. Round trip ~0.109 bp.
CLOCKS   FTMO stamps are Europe/Athens wall-clock, converted to UTC (DST-aware).

DISCOVERY RESULT (first half, already spent):
           A RAW  +2.82 bp/trade, t 7.0, n 4581, 25.9x cost
           B IMB  +1.58 bp/trade, t 10.5, n 4634, 14.5x cost

PASS CONDITION on the sealed half, for each variant independently:
           mean > 0  AND  edge/cost >= 5x  AND  t >= 3
Anything else is a FAIL and gets written up as one.
================================================================================================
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

CUT = j.index.min() + (j.index.max() - j.index.min())/2
fbid, fask, n = j.bid.values, j.ask.values, len(j)
dcode = pd.factorize(pd.DatetimeIndex(j.index).floor("D"))[0]; ndays = dcode.max()+1
sealed = np.asarray(j.index > CUT)

sv = (j.buy_vol - j.sell_vol)
tv = (j.buy_vol + j.sell_vol).replace(0, np.nan)
SIG = {"A RAW": sv.rolling(5, min_periods=5).sum(),
       "B IMB": sv.rolling(5, min_periods=5).sum()/tv.rolling(5, min_periods=5).sum()}

print(f"discovery  {j.index.min().date()} -> {CUT.date()}")
print(f"SEALED     {CUT.date()} -> {j.index.max().date()}   "
      f"({sealed.sum():,} of {n:,} minutes)\n")
print(f"{'variant':<9}{'sample':<12}{'n':>7}{'mean bp':>10}{'t':>7}{'median':>9}"
      f"{'win%':>7}{'drop10':>9}{'vs cost':>9}  verdict")
print("-"*88)

for name, c in SIG.items():
    av, s = c.abs().values, np.sign(c.values)
    hi = np.full(n, np.nan); lo = np.full(n, np.nan)
    for d in range(30, ndays):
        pr = av[dcode < d]; pr = pr[np.isfinite(pr)]
        if len(pr) < 1000: continue
        m = dcode == d
        hi[m] = np.quantile(pr, 0.90); lo[m] = np.quantile(pr, 0.60)
    E, i = [], 0
    while i < n:
        if np.isfinite(av[i]) and np.isfinite(hi[i]) and av[i] >= hi[i]:
            sg, k = s[i], i
            while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lo[k+1]) \
                    and av[k+1] >= lo[k+1] and s[k+1] == sg:
                k += 1
            E.append((i,k,sg)); i = k+1
        else: i += 1
    rows = []
    for i0,i1,sg in E:
        e = i0+1
        if e >= i1 or i1 >= n: continue
        r = ((fbid[i1]/fask[e]-1)*1e4) if sg>0 else ((fask[i1]/fbid[e]-1)*-1e4)
        rows.append((r, sealed[i0]))
    df = pd.DataFrame(rows, columns=["r","sealed"])
    for lab, sub in (("discovery", df[~df.sealed].r), ("SEALED", df[df.sealed].r)):
        v = sub.values
        if len(v) < 50: continue
        t = v.mean()/(v.std()/np.sqrt(len(v))); vc = v.mean()/0.109
        verdict = ""
        if lab == "SEALED":
            verdict = "PASS" if (v.mean() > 0 and vc >= 5 and t >= 3) else "FAIL"
        print(f"{name:<9}{lab:<12}{len(v):>7}{v.mean():>10.2f}{t:>7.1f}{np.median(v):>9.2f}"
              f"{np.mean(v>0):>6.1%}{np.sort(v)[:-10].mean():>9.2f}{vc:>8.1f}x  {verdict}")
    print()
