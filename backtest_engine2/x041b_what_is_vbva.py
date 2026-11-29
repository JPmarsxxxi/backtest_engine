"""What ARE vb/va in the Dukascopy panels? Decide before designing any signal around them.

vb/va are the volume fields of Dukascopy's separate BID and ASK candle feeds. That is NOT the same
as Lee-Ready style signed trade flow. Decisive test:

  Genuine signed order flow has a STRONG POSITIVE CONTEMPORANEOUS relationship with the price change
  in the same bar - buys lift the price, sells push it down. It is the most basic fact in
  microstructure. If (va - vb) has ~zero contemporaneous correlation with the same-minute return,
  it is not trade flow, and the order-splitting story does not apply.
"""
import glob
import numpy as np
import pandas as pd

FILES = sorted(glob.glob(r"C:\Users\User\backtest_engine\backtest_engine2\data\duka_us500_days\*.parquet"))[-120:]
d = pd.concat([pd.read_parquet(f) for f in FILES]).sort_index()
d = d[(d.bid > 0) & (d.ask > 0)]
print(f"US500 1-min: {len(d):,} bars, {d.index.min()} -> {d.index.max()}")

d["mid"] = (d.bid + d.ask) / 2
d["ret_bp"] = d.mid.pct_change() * 1e4
d["imb"] = d.va - d.vb
d["tot"] = d.va + d.vb
d["imb_n"] = d.imb / d.tot.replace(0, np.nan)

print("\n--- 1. are vb and va just the same series? ---")
print(f"  corr(vb, va)            {d.vb.corr(d.va):+.4f}")
print(f"  mean vb {d.vb.mean():.5f}   mean va {d.va.mean():.5f}   ratio {d.va.mean()/d.vb.mean():.4f}")
print(f"  median |va-vb| / (va+vb): {(d.imb.abs()/d.tot).median():.4f}")
print(f"  share of bars with va > vb: {(d.va > d.vb).mean():.3%}")

print("\n--- 2. THE DECISIVE TEST: contemporaneous corr with the same-bar return ---")
x = d[["ret_bp", "imb", "imb_n", "tot"]].dropna()
x = x[x.ret_bp.abs() < x.ret_bp.abs().quantile(0.999)]
print(f"  corr(imbalance,  same-bar return)   {x.imb.corr(x.ret_bp):+.4f}")
print(f"  corr(imbalance%, same-bar return)   {x.imb_n.corr(x.ret_bp):+.4f}")
print("  (genuine signed flow: expect strongly POSITIVE, typically +0.3 to +0.7)")

print("\n--- 3. does total volume track the SIZE of the move? (a sanity check that")
print("       the volume field is real at all) ---")
print(f"  corr(total volume, |return|)        {x.tot.corr(x.ret_bp.abs()):+.4f}")
print("  (real volume: expect clearly positive)")

print("\n--- 4. does imbalance predict the NEXT bar's return? ---")
y = d[["imb_n", "ret_bp"]].dropna().copy()
y["next"] = y.ret_bp.shift(-1)
y = y.dropna()
y = y[y.next.abs() < y.next.abs().quantile(0.999)]
print(f"  corr(imbalance%_t, return_t+1)      {y.imb_n.corr(y.next):+.4f}")

print("\n--- 5. is the imbalance itself persistent? (the long-memory claim) ---")
s = d.imb_n.dropna()
for lag in (1, 5, 15, 60, 240):
    print(f"  autocorr of imbalance% at {lag:>3} min: {s.autocorr(lag):+.4f}")
print("\n  for comparison, autocorr of RETURNS:")
r = d.ret_bp.dropna()
for lag in (1, 5, 15, 60):
    print(f"  autocorr of return at      {lag:>3} min: {r.autocorr(lag):+.4f}")
