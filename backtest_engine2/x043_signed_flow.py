"""#043 - ORDER SPLITTING / flow persistence on GENUINE signed order flow.

This is footprint idea #1, the one the market-maker lens was picked for ("flow is forecastable
where price is not"). It was parked when Dukascopy's vb/va turned out NOT to be signed flow -
their imbalance has -0.017 contemporaneous correlation with the same-bar return, and their
apparent "long memory" of +0.97 at 1min is an artifact of two near-identical volume series.

Binance aggTrades carries a real aggressor flag. Verified: +0.543 contemporaneous correlation with
the same-minute return, which is what genuine signed flow looks like.

WHY THIS NEEDS CAREFUL NULLS. Order flow autocorrelation is one of the most reproduced facts in
microstructure - it is positive in every market ever studied (Lillo-Farmer, Bouchaud). Measuring it
and finding "yes" proves nothing; it was guaranteed. Worse, flow persistence and price
unpredictability COEXIST everywhere: market makers already know flow persists and price it in.
So the measurements here are built to separate three different claims:

  A. does flow persist?                    (expected YES - and uninformative on its own)
     NULL: shuffle the SIGNS, keep the magnitudes. Isolates sign persistence from volume clustering.
  B. does flow predict FUTURE FLOW beyond volume clustering?   (the splitting footprint)
  C. does flow predict PRICE?              (the only one that pays)
     Scored in bp against FTMO's measured BTCUSD round trip of 0.16 bp.

Measurements only.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
RT_BP = {"btcusdt": 0.16, "ethusdt": 3.17}      # FTMO measured round trip, 2026-08-19
rng = np.random.default_rng(29)


def load(sym):
    fs = sorted(glob.glob(os.path.join(DATA, f"binance_{sym}_1m", "*.parquet")))
    out = []
    for f in fs:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if len(d):
            out.append(d)
    d = pd.concat(out).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    d["imb"] = (d.buy_vol - d.sell_vol) / (d.buy_vol + d.sell_vol).replace(0, np.nan)
    d["ret"] = d.close.pct_change() * 1e4
    d["day"] = d.index.date
    return d.dropna(subset=["imb", "ret"])


for sym in ("btcusdt", "ethusdt"):
    d = load(sym)
    print("=" * 84)
    print(f"{sym.upper()}   {len(d):,} minutes   {d.index.min().date()} -> {d.index.max().date()}"
          f"   ({d.day.nunique()} days)")
    print("=" * 84)

    print(f"  contemporaneous corr(imbalance, same-min return): "
          f"{d.imb.corr(d.ret):+.3f}   (real signed flow ~ +0.3 to +0.7)")
    print(f"  buy-aggressor share of volume: {(d.buy_vol.sum()/(d.buy_vol+d.sell_vol).sum()):.3f}")

    # ---------------- A. does flow persist, beyond volume clustering? -------------------------
    print("\n  A. FLOW PERSISTENCE  (null = same magnitudes, shuffled signs)")
    mag = d.imb.abs().values
    sgn = np.sign(d.imb.values)
    null_imb = pd.Series(mag * rng.permutation(sgn), index=d.index)
    print(f"     {'lag':>6}{'observed':>11}{'sign-shuffled':>15}")
    for lag in (1, 5, 15, 60, 240, 1440):
        print(f"     {lag:>6}{d.imb.autocorr(lag):>+11.4f}{null_imb.autocorr(lag):>+15.4f}")

    # ---------------- B. flow -> FUTURE FLOW ---------------------------------------------------
    print("\n  B. FLOW -> FUTURE FLOW  (the splitting footprint)")
    print(f"     {'horizon':>9}{'corr':>10}")
    for h in (5, 15, 60, 240):
        fwd = d.imb.rolling(h).mean().shift(-h)
        print(f"     {h:>9}{d.imb.corr(fwd):>+10.4f}")

    # ---------------- C. flow -> PRICE, the only one that pays ---------------------------------
    print("\n  C. FLOW -> FUTURE RETURN   (cost bar: FTMO round trip "
          f"{RT_BP[sym]:.2f} bp)")
    print(f"     {'horizon':>9}{'corr':>9}{'top-decile fwd bp':>20}{'bottom-decile':>15}"
          f"{'spread bp':>11}{'vs cost':>9}")
    q = pd.qcut(d.imb, 10, labels=False, duplicates="drop")
    for h in (1, 5, 15, 60, 240):
        fwd = (d.close.shift(-h) / d.close - 1) * 1e4
        c = d.imb.corr(fwd)
        hi = fwd[q == 9].mean()
        lo = fwd[q == 0].mean()
        spread = hi - lo
        print(f"     {h:>9}{c:>+9.4f}{hi:>20.3f}{lo:>15.3f}{spread:>11.3f}"
              f"{spread/RT_BP[sym]:>8.2f}x")
    print()

print("A high 'vs cost' needs BOTH legs tradable and ignores that you pay the round trip")
print("on every trade; it is an upper bound, not a result. Bar in this log is 5x.")
