"""#061 - two data-hygiene checks that were flagged and never resolved.

(A) FTMO MID: the Cell-1 Roll check read 0.6926bp embedded against 0.0662bp quoted - 10.5x. A mid
    should embed LESS than its quote. Candidate cause raised at Cell 1 and never tested: I take the
    LAST bid and the LAST ask within each minute from two separate feeds, so if they land at
    different instants, (bid+ask)/2 blends two moments and injects spurious serial covariance.
    TEST: rebuild the mid from TIMESTAMP-ALIGNED quotes (both sides carried forward to the same
    1-second grid, then sampled) and re-run Roll. If the 10.5x collapses, it was the construction.

(B) BINANCE PRICE: the historical run used trade prints (`close`), which the price-type table allows
    only "with bounce awareness". VWAP = quote/vol averages every trade in the minute across BOTH
    sides, so most of the bounce cancels. TEST: Roll on close vs Roll on VWAP.
"""
import numpy as np, pandas as pd, glob, os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import data_hygiene as dh

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

# ---------------- (A) FTMO mid ----------------------------------------------------------------
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))[-20:]
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
print(f"(A) FTMO BTCUSD, {len(f):,} one-SECOND quote rows "
      f"{f.index.min().date()} -> {f.index.max().date()}")

# the file is already 1-second last-quote on BOTH sides, i.e. already aligned to a common grid.
# so build two mids: (i) sampled at 1-min from that aligned 1s grid, (ii) last-of-minute per side.
aligned = f.resample("1s").last().ffill(limit=60)
mid_aligned = ((aligned.bid + aligned.ask) / 2).resample("1min").last().dropna()
lastper = f.resample("1min").agg(bid=("bid", "last"), ask=("ask", "last")).dropna()
mid_lastper = (lastper.bid + lastper.ask) / 2

half_q = ((lastper.ask - lastper.bid) / ((lastper.ask + lastper.bid) / 2) * 1e4 / 2).median()
r_al = dh.roll_effective_spread(mid_aligned)
r_lp = dh.roll_effective_spread(mid_lastper)
print(f"    quoted half-spread                       {half_q:>8.4f} bp")
print(f"    Roll on mid, last-of-minute per side     {r_lp:>8.4f} bp  ({r_lp/half_q:.1f}x)")
print(f"    Roll on mid, timestamp-aligned 1s grid   {r_al:>8.4f} bp  ({r_al/half_q:.1f}x)")
print(f"    identical series? {np.allclose(mid_aligned.reindex(mid_lastper.index).dropna().values[:5000], mid_lastper.dropna().values[:5000])}")
print(f"    -> if both read ~10x, the construction is NOT the cause")

# also: Roll on each SIDE alone, and on the bid-ask MIDPOINT of simultaneous ticks
r_bid = dh.roll_effective_spread(lastper.bid)
r_ask = dh.roll_effective_spread(lastper.ask)
print(f"    Roll on BID alone {r_bid:.4f} | on ASK alone {r_ask:.4f}"
      f"   (a one-sided series should embed ~the full half-spread)")

# ---------------- (B) Binance close vs VWAP ----------------------------------------------------
mo = [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      if os.path.getsize(x) > 2000][-18:]
b = pd.concat([pd.read_parquet(x, columns=["close", "quote", "vol", "high", "low"])
               for x in mo]).sort_index()
b = b[~b.index.duplicated(keep="first")]
b = b[b.vol > 0]
vwap = b.quote / b.vol
hl = (b.high + b.low) / 2
print(f"\n(B) Binance BTCUSDT, {len(b):,} minutes "
      f"{b.index.min().date()} -> {b.index.max().date()}")
for lab, s in (("close (trade print, used in x060)", b.close), ("VWAP = quote/vol", vwap),
               ("(high+low)/2", hl)):
    rr = dh.roll_effective_spread(s)
    ac = pd.Series(np.diff(np.log(s.values)) * 1e4).autocorr(1)
    print(f"    {lab:<36} Roll {rr:>8.4f} bp   1-min return autocorr {ac:+.4f}")
print("    -> a bouncing series shows LARGE Roll and NEGATIVE return autocorrelation;")
print("       VWAP averaging both sides should reduce both.")
