"""Is the FTMO/Binance 'basis' real, or did I misalign the clocks?

MT5 time_msc is documented as epoch ms, but many brokers stamp in SERVER time (EET, UTC+2/+3).
If so, treating it as UTC shifts FTMO 2-3 hours against Binance and destroys the correlation -
which is exactly what a +0.007 return correlation and a +-30bp gap look like.

Scan the shift that maximises correlation of 1-min returns. A peak away from 0 means every
FTMO-timestamped result today needs revisiting.
"""
import glob, os, numpy as np, pandas as pd
D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))[-12:]
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
fm = f.resample("1min").last().dropna()
fm["mid"] = (fm.bid + fm.ask) / 2

bs = sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
b = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
b = b[~b.index.duplicated(keep="first")]

lo = max(fm.index.min(), b.index.min()); hi = min(fm.index.max(), b.index.max())
fm = fm[(fm.index >= lo) & (fm.index <= hi)]; b = b[(b.index >= lo) & (b.index <= hi)]
print(f"overlap {lo} -> {hi}   FTMO {len(fm):,}  Binance {len(b):,}\n")

rb = b.close.pct_change() * 1e4
print(f"{'shift (min)':>12}{'corr of 1-min returns':>24}{'median |gap| bp':>18}")
best = (None, -9)
for sh in (-240,-180,-120,-60,-3,-2,-1,0,1,2,3,60,120,180,240):
    rf = fm.mid.shift(-sh).pct_change() * 1e4
    j = pd.concat([rb.rename("b"), rf.rename("f")], axis=1).dropna()
    if len(j) < 1000: continue
    c = j.b.corr(j.f)
    g = pd.concat([b.close.rename("b"), fm.mid.shift(-sh).rename("f")], axis=1).dropna()
    gap = ((g.f / g.b - 1) * 1e4).abs().median()
    mark = ""
    if c > best[1]: best = (sh, c); mark = ""
    print(f"{sh:>12}{c:>24.4f}{gap:>18.1f}")
print(f"\nbest shift: {best[0]} min, corr {best[1]:.4f}")
