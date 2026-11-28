"""#062 - de-bounce the Binance close with data-hygiene's own identity, not with a smoother.

x061 showed VWAP and (H+L)/2 are WORSE substitutes: both manufacture +0.21 / +0.31 one-minute
return autocorrelation out of smoothing, which is exactly the pattern a continuation strategy tests
for. Reaching for them was ad hoc.

The doc gives the formula:      p = m + c*b        ->      m = p - c*b
  c  half-spread, measurable    -> Roll on the close series
  b  which side got recorded    -> the sign of that minute's flow imbalance (buy_vol vs sell_vol)

This is the bias in question: we enter BECAUSE buying is happening, so at entry b=+1 and the close
sits at the ask. The identity says subtract c to recover the mid.

Checks, in order:
  1. does the corrected series behave better than close, VWAP and (H+L)/2 on autocorrelation?
  2. how large is the correction at OUR entry bars specifically vs everywhere?
  3. what does it do to the measured edge - i.e. how much of the 1.4bp FTMO/Binance gap does it
     account for?
"""
import numpy as np, pandas as pd, glob, os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import data_hygiene as dh

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
# BUG FIXED: the previous version took the last 30 entries of a monthly+daily list, which were all
# DAILY files - one month of data, on which Roll found no bounce and returned nan.
# Use the MONTHLY archive for a multi-year span, and measure c on the whole of it.
mo = [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      if os.path.getsize(x) > 2000][-24:]
b = pd.concat([pd.read_parquet(x, columns=["close", "quote", "vol", "high", "low",
                                           "buy_vol", "sell_vol"]) for x in mo]).sort_index()
b = b[~b.index.duplicated(keep="first")]
b = b[(b.vol > 0) & ((b.buy_vol + b.sell_vol) > 0)]
print(f"{len(b):,} minutes  {b.index.min().date()} -> {b.index.max().date()}")

c_bp = dh.roll_effective_spread(b.close)
print(f"c (Roll half-spread on close): {c_bp:.4f} bp\n")

imb = ((b.buy_vol - b.sell_vol) / (b.buy_vol + b.sell_vol)).values
close = b.close.values
# b in the identity is which side the print landed on. Use the minute's imbalance as its estimate,
# both as a SIGN (pure +-1) and SCALED (partial, since not every minute is fully one-sided).
m_sign = close * (1 - c_bp / 1e4 * np.sign(imb))
m_scal = close * (1 - c_bp / 1e4 * imb)
vwap = (b.quote / b.vol).values
hl = ((b.high + b.low) / 2).values

print("1. ONE-MINUTE RETURN AUTOCORRELATION (real BTC is ~0; large |values| are construction)")
for lab, s in (("close (trade print)", close), ("VWAP", vwap), ("(H+L)/2", hl),
               ("m = p - c*sign(b)", m_sign), ("m = p - c*b  (scaled)", m_scal)):
    r = np.diff(np.log(s)) * 1e4
    print(f"   {lab:<26}{pd.Series(r).autocorr(1):+.4f}")

print("\n2. SIZE OF THE CORRECTION")
adj = (m_scal / close - 1) * 1e4
print(f"   all minutes      : mean {adj.mean():+.4f} bp, sd {adj.std():.4f}")
sig = pd.Series(b.buy_vol - b.sell_vol).rolling(5).sum().values / \
      pd.Series(b.buy_vol + b.sell_vol).rolling(5).sum().values
hi = np.nanquantile(np.abs(sig), 0.90)
trig = np.abs(sig) >= hi
print(f"   at trigger bars  : mean {adj[trig].mean():+.4f} bp"
      f"   (n {int(trig.sum()):,})")
print(f"   -> at entry the correction is {'AGAINST' if adj[trig].mean() < 0 else 'FOR'} the trade,"
      f" as the identity predicts")

print("\n3. EFFECT ON THE MEASURED EDGE (h=60 hold, entry trigger+1, no cost charged)")
n = len(b)
s_ = np.sign(sig)
E, i = [], 0
while i < n:
    if np.isfinite(np.abs(sig)[i]) and np.abs(sig)[i] >= hi:
        sg0, k = s_[i], i
        while k+1 < n and np.isfinite(np.abs(sig)[k+1]) and np.abs(sig)[k+1] >= np.nanquantile(np.abs(sig), .60) and s_[k+1] == sg0:
            k += 1
        E.append((i, k, sg0)); i = k+1
    else: i += 1
for lab, s in (("close", close), ("m = p - c*sign(b)", m_sign), ("m = p - c*b scaled", m_scal)):
    r = [ (s[i0+1+60]/s[i0+1]-1)*1e4*sg0 for i0, i1, sg0 in E if i0+1+60 < n ]
    r = np.array(r)
    print(f"   {lab:<22}{r.mean():+8.3f} bp   t {r.mean()/(r.std()/np.sqrt(len(r))):+6.1f}"
          f"   n {len(r):,}")
print(f"\n   FTMO-mid engine run on the overlapping year: +1.076 bp (net of real costs)")
