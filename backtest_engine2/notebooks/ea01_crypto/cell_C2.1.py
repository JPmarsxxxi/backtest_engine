"""cell_C2.1 — EDA: existence of sign-disagreement between retail and top-trader z-scores.

Sub-claim (SUBCLAIMS.md, C2.1): `sum_toptrader_long_short_ratio` and `count_long_short_ratio`
z-scores actually disagree in sign often enough to build a divergence signal (not a rare edge case)
on coverage-matched bars.

Decision rule (see cell_C2.1_rule.md, written before this code):
  supported   if 10% <= disagreement_rate <= 90% AND coverage-matched n >= 500
  refuted     if disagreement_rate < 10% OR disagreement_rate > 90%
  inconclusive if coverage-matched n < 500 (regardless of rate)

Universe/window: BTC, explore only (2020-09-01 -> 2022-12-31). ETH is C2.6's job, not this cell's.
Z-window: 7-day trailing causal, time-based ('7D'), min_periods = 288 non-null obs (~1 day of 5m
bars), applied identically to both legs (see rule file for why this window was picked).
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import guard as G
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cellplot import PAL, GRAY, SURFACE, TEXT, TEXT2, GRID, setup

RUN = "notebooks/ea01_crypto"
CELL = "C2.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 INCLUSIVE
# (verification fix, 2026-09-20: this was miscoded as 2022-12-31 (exclusive), which silently dropped
# the last calendar day of explore, 2022-12-31, from every number this cell produces. That day is
# also the run's own pre-registered explore/confirm boundary (SUBCLAIMS.md: "Explore: 2020-09-01 ->
# 2022-12-31. Confirm: 2023-01-01 -> ..."), and matches the convention already used in cell_C1.4.py
# (EXPLORE_END = 2023-01-01, "explore is ... 2022-12-31 inclusive"). See cell_C2.1_report.md,
# "December 2022 correction" section.)
MIN_PERIODS = 288          # ~1 day of 5-minute bars
WINDOW = "7D"
ROBUSTNESS_WINDOWS = {"1D": "1D", "3D": "3D", "14D": "14D"}

# ---------------------------------------------------------------------------
# load — through the guard only
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL,
             cols=["count_long_short_ratio", "sum_toptrader_long_short_ratio"],
             with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index < EXPLORE_END)].copy()
print(f"explore rows: {len(explore):,}  {explore.index.min()} -> {explore.index.max()}")

raw_count = explore["count_long_short_ratio"]
raw_top = explore["sum_toptrader_long_short_ratio"]

print(f"raw non-null: count_long_short_ratio {raw_count.notna().mean()*100:.2f}%  "
      f"sum_toptrader_long_short_ratio {raw_top.notna().mean()*100:.2f}%")


def rolling_z(s: pd.Series, window: str, min_periods: int) -> pd.Series:
    """Trailing causal z-score, time-based window ending at t. Gaps in coverage simply reduce the
    number of valid observations feeding mean/std within the window; nothing beyond t is used."""
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std()
    z = (s - mean) / std
    return z


# ---------------------------------------------------------------------------
# headline: 7-day window
# ---------------------------------------------------------------------------
z_count = rolling_z(raw_count, WINDOW, MIN_PERIODS)
z_top = rolling_z(raw_top, WINDOW, MIN_PERIODS)

matched = pd.DataFrame({"z_count": z_count, "z_top": z_top}).dropna()
n_matched = len(matched)

sign_count = np.sign(matched["z_count"])
sign_top = np.sign(matched["z_top"])
disagree = (sign_count != sign_top) & (sign_count != 0) & (sign_top != 0)
# ties where either sign is exactly 0 (no lean) counted as agreement per the rule file
agree_or_tie = ~disagree

disagreement_rate = disagree.mean()
print(f"\nz-eligible coverage-matched bars (7D window, min_periods={MIN_PERIODS}): {n_matched:,}")
print(f"disagreement rate (7D headline): {disagreement_rate*100:.2f}%")

# sign breakdown for context
n_zero_either = int(((sign_count == 0) | (sign_top == 0)).sum())
print(f"bars with an exact-zero sign on either leg (treated as agreement): {n_zero_either}")

# ---------------------------------------------------------------------------
# robustness: 1D / 3D / 14D windows — reported, no headline status
# ---------------------------------------------------------------------------
robustness = {}
for label, w in ROBUSTNESS_WINDOWS.items():
    zc = rolling_z(raw_count, w, MIN_PERIODS)
    zt = rolling_z(raw_top, w, MIN_PERIODS)
    m = pd.DataFrame({"zc": zc, "zt": zt}).dropna()
    sc, st = np.sign(m["zc"]), np.sign(m["zt"])
    dis = (sc != st) & (sc != 0) & (st != 0)
    robustness[label] = {"n_matched": len(m), "disagreement_rate": dis.mean()}
    print(f"robustness [{label}]: n={len(m):,}  disagreement_rate={dis.mean()*100:.2f}%")

# ---------------------------------------------------------------------------
# decision rule
# ---------------------------------------------------------------------------
if n_matched < 500:
    verdict = "INCONCLUSIVE"
    reason = f"coverage-matched n={n_matched} < 500"
elif disagreement_rate < 0.10 or disagreement_rate > 0.90:
    verdict = "REFUTED"
    reason = f"disagreement rate {disagreement_rate*100:.2f}% outside [10%, 90%]"
else:
    verdict = "SUPPORTED"
    reason = f"disagreement rate {disagreement_rate*100:.2f}% inside [10%, 90%], n={n_matched:,} >= 500"

print(f"\nVERDICT: {verdict}  ({reason})")

# ---------------------------------------------------------------------------
# monthly rolling agreement/disagreement rate, for the plot -- pooled number can hide a
# coverage-driven artifact (2022 blackout sits inside explore)
# ---------------------------------------------------------------------------
monthly = disagree.astype(float).resample("MS").agg(["mean", "count"])
monthly.columns = ["disagreement_rate", "n"]
monthly_display = monthly[monthly["n"] >= 50]   # months with too few z-eligible bars are not plotted as a rate

# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
setup()
fig, ax = plt.subplots(figsize=(9.8, 4.6))
ax.plot(monthly_display.index, monthly_display["disagreement_rate"] * 100,
        color=PAL[0], marker="o", markersize=4, label="monthly disagreement rate (n>=50 z-eligible bars)")
ax.axhline(disagreement_rate * 100, color=GRAY, linestyle="--", linewidth=1.3,
           label=f"explore pooled: {disagreement_rate*100:.1f}%")
ax.axhspan(10, 90, color=PAL[0], alpha=0.06, zorder=0, label="supported band [10%, 90%]")
ax.set_ylabel("disagreement rate (%)")
ax.set_xlabel("month (explore window)")
title = (f"C2.1 SUPPORTED: retail vs top-trader z-scores disagree {disagreement_rate*100:.1f}% "
         f"of {n_matched:,} coverage-matched bars"
         if verdict == "SUPPORTED" else
         f"C2.1 {verdict}: disagreement rate {disagreement_rate*100:.1f}% (n={n_matched:,})")
ax.set_title(title, fontsize=12)
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
fig.tight_layout()

import os
os.makedirs("plots", exist_ok=True)
plot_path = os.path.join("plots", "cell_C2.1_sign_disagreement_rate.png")
fig.savefig(plot_path, bbox_inches="tight")
plt.close(fig)
print(f"[plot] {plot_path}")

# ---------------------------------------------------------------------------
# summary table for the report
# ---------------------------------------------------------------------------
summary = pd.DataFrame([
    {"window": "1D", **robustness["1D"]},
    {"window": "3D", **robustness["3D"]},
    {"window": "7D (headline)", "n_matched": n_matched, "disagreement_rate": disagreement_rate},
    {"window": "14D", **robustness["14D"]},
])
print("\nSummary across windows:")
print(summary.to_string(index=False))
