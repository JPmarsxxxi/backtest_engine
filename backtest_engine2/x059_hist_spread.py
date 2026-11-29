"""#059 - how much did the spread actually MOVE over 2017-2026?

Any historical test needs a cost, and FTMO quotes only exist for the last year. Charging today's
0.1325bp as a constant across nine years would assume nothing changed - and BTC in 2017-19 was a far
thinner market, so a constant would UNDERSTATE cost exactly in the years being used as evidence.
At a margin of 0.399bp a 3x spread error flips the sign, so this assumption decides the answer.

Uses the engine's own OHLC estimator (skills/04-costs.md 4b): Abdi-Ranaldo, zero-dependency.
It estimates BINANCE's spread, not FTMO's - so the series is SCALED so its last 12 months match the
0.1325bp measured on FTMO. That anchors one end to a real measurement and lets the rest carry
genuine historical variation. It still assumes FTMO moved proportionally with Binance, which is
unverifiable and stated rather than hidden.

Output is the spread series only. No strategy is run here.
"""
import numpy as np, pandas as pd, glob, os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")
from backtest.costs import spread_source as ss

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
FTMO_MEASURED = 0.1325 / 2          # measured HALF-spread on FTMO BTCUSD

mo = [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      if os.path.getsize(x) > 2000]
d = pd.concat([pd.read_parquet(x) for x in mo]).sort_index()
d = d[~d.index.duplicated(keep="first")]
d = d[(d.high >= d.low) & (d.low > 0)]
print(f"{len(d):,} minutes  {d.index.min().date()} -> {d.index.max().date()}")

# hourly bars: the estimator is noisy on 1-min crypto and AR wants a stable high/low range
h = d.resample("1h").agg(open=("open","first"), high=("high","max"),
                         low=("low","min"), close=("close","last")).dropna()
print(f"aggregated to {len(h):,} hourly bars for the estimator")

est = ss.estimate(h[["high"]].rename(columns={"high": "BTC"}),
                  h[["low"]].rename(columns={"low": "BTC"}),
                  h[["close"]].rename(columns={"close": "BTC"}),
                  h[["open"]].rename(columns={"open": "BTC"}),
                  method="abdi_ranaldo", window=168)          # 1 week of hourly bars
s = est["BTC"].replace([np.inf, -np.inf], np.nan).dropna()
s = s[s > 0]
print(f"estimator produced {len(s):,} values, median {s.median():.4f} bp (Binance, unscaled)")

last12 = s[s.index >= s.index.max() - pd.Timedelta(days=365)]
scale = FTMO_MEASURED / last12.median()
sc = s * scale
print(f"scaling so the last 12 months match FTMO's measured {FTMO_MEASURED:.4f} bp half-spread")
print(f"  scale factor {scale:.4f}\n")

print(f"{'year':<7}{'half-spread bp':>16}{'vs today':>10}{'round trip':>12}{'n hours':>9}")
print("-"*56)
base = sc[sc.index >= sc.index.max() - pd.Timedelta(days=365)].median()
for y, g in sc.groupby(sc.index.year):
    if len(g) < 500: continue
    print(f"{y:<7}{g.median():>16.4f}{g.median()/base:>9.1f}x{g.median()*2:>12.4f}{len(g):>9,}")
print(f"\nmargin on the engine run was 0.399 bp. A year whose round trip exceeds ~2x the")
print(f"current {FTMO_MEASURED*2:.3f} bp would have consumed the whole edge in that period.")
sc.to_frame("half_bp").to_parquet(os.path.join(D, "btc_hist_halfspread_hourly.parquet"))
print(f"\nsaved -> data/btc_hist_halfspread_hourly.parquet ({len(sc):,} hourly values)")
