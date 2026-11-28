"""#064 - does FTMO's CFD quote LAG Binance spot? If so, that is the edge, not flow.

The whole discrepancy is: on FTMO prices the rule makes +1.34bp gross, on Binance prices it loses,
same year, same rule, after correcting for bounce and costs. Candidate mechanism:

  #047 showed flow impact on Binance is IMMEDIATE - 99.5% of the move is in Binance's price within
  one minute. So on Binance there is nothing left to capture by the time you see the flow.
  FTMO is a CFD whose quote a market maker sets off spot. If that quote FOLLOWS Binance with a lag,
  Binance flow predicts FTMO's price simply because FTMO has not finished moving.

Then the strategy is not "flow predicts price" - it is "the CFD lags the tape", and we have been
reading the tape a step ahead of the venue we trade on.

TEST: cross-correlate 1-min returns at leads and lags. If FTMO lags, corr(binance_t, ftmo_{t+k})
peaks at k>0. A pure basis with no lag peaks at k=0.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fm[["mid"]], how="inner").dropna()
print(f"{len(J):,} overlapping minutes  {J.index.min().date()} -> {J.index.max().date()}\n")

rb = pd.Series(np.r_[np.nan, np.diff(np.log(J.close.values))*1e4], index=J.index)
rf = pd.Series(np.r_[np.nan, np.diff(np.log(J["mid"].values))*1e4], index=J.index)

print("1. CROSS-CORRELATION of 1-min returns")
print(f"   k>0 means FTMO moves AFTER Binance (FTMO lags)")
print(f"   {'k (min)':>9}{'corr(binance_t, ftmo_t+k)':>28}")
best = (None, -9)
for k in (-3,-2,-1,0,1,2,3,5,10):
    c = rb.corr(rf.shift(-k))
    if c > best[1]: best = (k, c)
    print(f"   {k:>9}{c:>28.4f}")
print(f"   peak at k={best[0]}  (k=0 means no lag; k>0 means FTMO follows)")

print("\n2. DOES BINANCE FLOW PREDICT THE *NEXT* MINUTE ON EACH VENUE?")
sv, tv = (J.buy_vol - J.sell_vol), (J.buy_vol + J.sell_vol).replace(0, np.nan)
imb = (sv.rolling(5, min_periods=5).sum()/tv.rolling(5, min_periods=5).sum())
z = ((imb - imb.rolling(1440, min_periods=200).mean())
     / imb.rolling(1440, min_periods=200).std().replace(0, np.nan))
print(f"   {'horizon':>9}{'-> Binance':>14}{'-> FTMO':>12}{'FTMO - Binance':>17}")
for h in (1, 5, 15, 30, 60):
    fb = (J.close.shift(-h)/J.close - 1)*1e4
    ff = (J["mid"].shift(-h)/J["mid"] - 1)*1e4
    m = z.notna() & fb.notna() & ff.notna()
    bb = np.polyfit(z[m], fb[m], 1)[0]
    ffv = np.polyfit(z[m], ff[m], 1)[0]
    print(f"   {h:>9}{bb:>14.4f}{ffv:>12.4f}{ffv-bb:>17.4f}")
print("   (bp of forward move per 1sd of flow. If FTMO lags, its column is LARGER.)")

print("\n3. THE BASIS ITSELF - does it mean-revert, i.e. does FTMO catch up?")
gap = (J["mid"]/J.close - 1)*1e4
gd = gap - gap.rolling(1440, min_periods=200).mean()
print(f"   gap sd (detrended): {gd.std():.3f} bp")
for k in (1, 5, 15, 60):
    print(f"   corr(gap_t, gap change over next {k:>2}m): "
          f"{gd.corr((gd.shift(-k)-gd)):+.4f}   (negative = catches up)")
