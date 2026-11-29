# =================================================================================================
# x099 — BTC probability / EV arc.  CELL 1: setup + load everything ONCE.
#
# Everything defined here stays in the kernel and is reused by every later cell, so no cell after
# this one touches the disk for price data.
#
# Split discipline: SPLITS.md.  TRAIN only.  load_minute() REFUSES val/test unless explicitly
# overridden, so the seal is enforced by code rather than by memory.
#
# COST MODEL — three parts, only two of which are constant:
#   commission  6.50 bp round trip.  FIXED: 0.0325% per side of notional, contractual
#               (ftmo.com, verified 2026-08-26; banked in x098_crypto_cost_menu.py).
#   swap        8.22 bp per rollover crossed.  FIXED: -30%/yr / 365, published rate.
#   spread      NOT FIXED.  FTMO quotes BTC at a fixed ~$1.00 spread, so the cost in BASIS POINTS
#               is 10,000 / price and therefore moves with the price level:
#                   $77,480 -> 0.13 bp   |   $20,000 -> 0.50 bp   |   $3,200 -> 3.13 bp
#               x098's 0.129 bp was measured at BTC $77,480 and is NOT valid across a sample where
#               BTC ranged ~$3.2k-$69k.  Charged per-day here as 5000/P_entry + 5000/P_exit
#               (half the spread paid on each leg), per data-hygiene.md rule 3: price the spread at
#               the trade, never as a pooled median.
#
# STATED ASSUMPTION, not a measurement: returns come from Binance 2017-2023, costs from FTMO's 2026
# fee schedule.  FTMO's crypto CFD did not exist for most of this window.  This prices the question
# "what would this signal cost to trade TODAY at the venue we would actually use".
# =================================================================================================
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup

setup()
import matplotlib.pyplot as plt

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x099_prob_ev_btc")

# ---- constants ----------------------------------------------------------------------------------
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SPLITS = {                                   # SPLITS.md — declared 2026-09-03, before any estimator
    "train": ("2017-08-18", "2023-03-19"),
    "val": ("2023-03-25", "2023-11-30"),
    "test": ("2023-12-06", "2024-07-31"),
}
COMM_BP = 6.50                               # round trip, fixed by contract
SWAP_BP = 8.22                               # per rollover crossed, fixed published rate
SPREAD_USD = 1.00                            # FTMO BTCUSD quoted spread, in dollars — NOT in bp
CLOSE_TOL_MIN = 60                           # a day is valid if its last 1m bar is within this of 23:59


def spread_bp(price):
    """Half-spread on one leg, in bp. A fixed dollar spread is a MOVING bp cost."""
    return 0.5 * SPREAD_USD / price * 1e4


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion. Returns (lo%, hi%)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return 100 * (c - h), 100 * (c + h)


def _files(split):
    lo, hi = SPLITS[split]
    return [f for f in sorted(glob.glob(os.path.join(DATA, "binance_btcusdt_1m", "*.parquet")))
            if lo <= os.path.basename(f)[:10] <= hi]


def load_minute(split="train", i_know_what_im_doing=False):
    """1-minute closes for one declared split. Refuses val/test unless explicitly overridden."""
    if split != "train" and not i_know_what_im_doing:
        raise RuntimeError(
            f"split={split!r} is CLOSED (SPLITS.md). Opening it is a decision, not a default. "
            f"Pass i_know_what_im_doing=True only after that decision is made and recorded."
        )
    df = pd.concat([pd.read_parquet(f, columns=["close"]) for f in _files(split)]).sort_index()
    return df[~df.index.duplicated(keep="last")]


# ---- load ---------------------------------------------------------------------------------------
m1 = load_minute("train")                    # 1-minute closes, ~2.9M rows — the shared panel
print(f"1m panel:  {len(m1):,} bars   {m1.index.min()} -> {m1.index.max()}")

# daily closes = last 1m bar of each UTC day, dropping days with no close at the boundary
last_ts = m1.index.to_series().groupby(m1.index.normalize()).last()
early_min = 1439 - (last_ts.dt.hour * 60 + last_ts.dt.minute)
valid = early_min <= CLOSE_TOL_MIN
dropped = list(valid.index[~valid].strftime("%Y-%m-%d"))
daily = m1["close"].groupby(m1.index.normalize()).last()[valid]
daily.index = daily.index.tz_localize(None).normalize()
print(f"daily:     {len(daily):,} days   dropped for no valid close: {dropped}")

# ---- returns, per-day cost, and the three outcome classes -----------------------------------------
ret = daily.pct_change().dropna()
dates = ret.index
p_entry = daily.shift(1).reindex(dates).values     # yesterday's close = entry
p_exit = daily.reindex(dates).values               # today's close     = exit

cost_bp = spread_bp(p_entry) + spread_bp(p_exit) + COMM_BP + SWAP_BP   # 24h hold = 1 rollover
cost = cost_bp / 1e4

CLS = {0: "up", 1: "side", 2: "down"}
y = np.where(ret.values > cost, 0, np.where(ret.values < -cost, 2, 1))

print(f"\nreturns:   {len(ret):,}")
print(f"cost bp:   mean {cost_bp.mean():.2f}   min {cost_bp.min():.2f}   max {cost_bp.max():.2f}"
      f"   (spread part: {spread_bp(p_entry).min()+spread_bp(p_exit).min():.2f} -> "
      f"{spread_bp(p_entry).max()+spread_bp(p_exit).max():.2f} bp)")
print(f"           at the OLD fixed 14.85 bp the sample would have been mispriced by up to "
      f"{cost_bp.max()-14.85:.2f} bp")
for k, name in CLS.items():
    n_k = int((y == k).sum())
    lo, hi = wilson(n_k, len(y))
    print(f"  {name:>4}: {n_k:>5}  {100*n_k/len(y):6.2f}%  [{lo:.2f}, {hi:.2f}]")

# ---- plot: the sample, the split map, and the cost that actually gets charged ---------------------
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))

ax[0].plot(daily.index, daily.values, color=PAL[0], lw=1.2)
ax[0].set_yscale("log")
ax[0].set_ylabel("BTCUSDT close, USD (log)")
ax[0].set_xlabel("date")
tr0, tr1 = pd.Timestamp(SPLITS["train"][0]), pd.Timestamp(SPLITS["train"][1])
ax[0].axvspan(tr0, tr1, color=PAL[0], alpha=0.07)
ax[0].axvline(tr1, color=GRAY, ls="--", lw=1.4)
ax[0].annotate(f"TRAIN  {len(ret):,} days\nall EDA runs here", xy=(tr0 + (tr1 - tr0) * 0.45, daily.max() * 0.45),
               ha="center", fontsize=10, color="#52514e")
ax[0].annotate("VAL / TEST / SEALED\nnot loaded", xy=(tr1, daily.min() * 2.0), ha="right",
               fontsize=9, color=GRAY)
ax[0].set_title(f"The sample this arc may look at\n{dates[0].date()} to {dates[-1].date()},  "
                f"up {100*(y==0).mean():.1f}% / side {100*(y==1).mean():.1f}% / down {100*(y==2).mean():.1f}%")

ax[1].plot(dates, cost_bp, color=PAL[5], lw=1.2, label="charged (spread = $1.00 / price)")
ax[1].axhline(14.85, color=GRAY, ls="--", lw=1.4, label="the fixed 14.85 bp I was using")
ax[1].set_ylabel("round-trip cost, bp")
ax[1].set_xlabel("date")
ax[1].legend(frameon=False, fontsize=9)
ax[1].set_title(f"A fixed $1 spread is not a fixed bp cost\ncost runs {cost_bp.min():.1f}-{cost_bp.max():.1f} bp; "
                f"worst in {dates[np.argmax(cost_bp)].strftime('%b %Y')} when BTC was ${p_exit[np.argmax(cost_bp)]:,.0f}")

fig.tight_layout()
cellplot(fig, 1, "sample_splits_and_cost")
