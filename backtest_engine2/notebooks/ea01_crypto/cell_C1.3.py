"""cell_C1.3 — EDA: is the raw (non-z-scored) `count_long_short_ratio` actually a slow-moving
stock, consistent with C1's mechanism ("retail accounts are structurally slow to reposition")?

Sub-claim (SUBCLAIMS.md, C1.3): Retail accounts are actually "structurally slow to reposition" —
check the day-over-day autocorrelation of the raw ratio (not its z-score) is high (i.e. it's a
slow-moving stock, consistent with the mechanism).

Decision rule (see cell_C1.3_rule.md, written before this code, NOT edited here):
  supported    if 1-day autocorrelation >= 0.5 AND valid lag-pairs >= 500
  refuted      if 1-day autocorrelation <  0.5 (with >=500 valid pairs)
  inconclusive if valid lag-pairs < 500, regardless of the computed correlation

Universe/window: BTC, explore only (2020-09-01 -> 2022-12-31 inclusive, EXPLORE_END exclusive upper
bound 2023-01-01, matching cell_C1.4.py / cell_C2.1.py / cell_C2.2.py's corrected convention).

Test: time-based 1-calendar-day lag Pearson autocorrelation of the RAW (non-z-scored) level of
`count_long_short_ratio`, on covered bars only (both t and t-1day non-null). Lag itself is fixed by
the sub-claim's own wording at 1 day; 3d/7d are context/robustness only, per the rule file.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import guard as G
from cellplot import PAL, GRAY, SURFACE, TEXT, TEXT2, GRID, setup

RUN = "notebooks/ea01_crypto"
CELL = "C1.3"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 INCLUSIVE
MIN_PAIRS = 500
SUPPORT_THRESHOLD = 0.5
LAGS_DAYS = {"1D": 1, "3D": 3, "7D": 7}
HEADLINE_LAG = "1D"

# ---------------------------------------------------------------------------
# load — through the guard only
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL,
             cols=["count_long_short_ratio"],
             with_funding=False)

raw_full = df["count_long_short_ratio"]
print(f"full loaded index: {raw_full.index.min()} -> {raw_full.index.max()}  rows={len(raw_full):,}")

explore_mask = pd.Series(
    (raw_full.index >= EXPLORE_START) & (raw_full.index < EXPLORE_END), index=raw_full.index
)
raw_explore = raw_full[explore_mask]
n_raw_nonnull_explore = int(raw_explore.notna().sum())
print(f"explore rows: {len(raw_explore):,}  {raw_explore.index.min()} -> {raw_explore.index.max()}")
print(f"raw non-null bars in explore: {n_raw_nonnull_explore:,} "
      f"({n_raw_nonnull_explore / len(raw_explore) * 100:.2f}% of explore bars)")


def lag_pairs(raw: pd.Series, lag_days: int, window_mask: pd.Series) -> pd.DataFrame:
    """Build (raw[t], raw[t - lag_days]) pairs using a calendar-day shift onto the same 5-minute
    grid, restricted to bars t that fall inside the explore window. Uses the FULL raw series
    (not pre-clipped) for the lagged side so bars near the explore start can still be paired with
    data from just before it; only the anchor bar t itself must be in explore."""
    shifted = raw.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag_days)
    shifted = shifted.reindex(raw.index)   # shifted[t] now holds raw[t - lag_days]
    pairs = pd.DataFrame({"t": raw, "t_minus_lag": shifted})
    pairs = pairs[window_mask.reindex(pairs.index, fill_value=False)]
    pairs = pairs.dropna()
    return pairs


results = {}
for label, lag_days in LAGS_DAYS.items():
    pairs = lag_pairs(raw_full, lag_days, explore_mask)
    n = len(pairs)
    corr = pairs["t"].corr(pairs["t_minus_lag"]) if n > 1 else np.nan
    results[label] = {"lag_days": lag_days, "n_pairs": n, "autocorr": corr}
    print(f"lag={label}: n_pairs={n:,}  autocorr={corr:.4f}" if n > 1 else f"lag={label}: n_pairs={n} (too few)")

headline = results[HEADLINE_LAG]
n_matched = headline["n_pairs"]
autocorr_1d = headline["autocorr"]

# ---------------------------------------------------------------------------
# decision rule
# ---------------------------------------------------------------------------
if n_matched < MIN_PAIRS:
    verdict = "INCONCLUSIVE"
    reason = f"valid 1-day lag-pairs n={n_matched} < {MIN_PAIRS}"
elif autocorr_1d < SUPPORT_THRESHOLD:
    verdict = "REFUTED"
    reason = f"1-day autocorrelation {autocorr_1d:.4f} < {SUPPORT_THRESHOLD} (n={n_matched:,} >= {MIN_PAIRS})"
else:
    verdict = "SUPPORTED"
    reason = f"1-day autocorrelation {autocorr_1d:.4f} >= {SUPPORT_THRESHOLD} (n={n_matched:,} >= {MIN_PAIRS})"

print(f"\nVERDICT: {verdict}  ({reason})")

# ---------------------------------------------------------------------------
# monthly-resolution view of the 1-day-lag correlation across explore
# ---------------------------------------------------------------------------
pairs_1d = lag_pairs(raw_full, 1, explore_mask)
pairs_1d["month"] = pairs_1d.index.to_period("M").to_timestamp()

monthly_rows = []
for month, g in pairs_1d.groupby("month"):
    n_m = len(g)
    c_m = g["t"].corr(g["t_minus_lag"]) if n_m > 1 else np.nan
    monthly_rows.append({"month": month, "n": n_m, "autocorr": c_m})
monthly = pd.DataFrame(monthly_rows).set_index("month").sort_index()
monthly_display = monthly[monthly["n"] >= 50]   # months with too few pairs are not plotted as a rate

print("\nMonthly 1-day-lag autocorrelation (n>=50 pairs shown):")
print(monthly_display.to_string())

# ---------------------------------------------------------------------------
# plot: (1) ACF bar chart at 1/3/7 days vs the 0.5 line, (2) monthly 1-day-lag corr across explore
# ---------------------------------------------------------------------------
setup()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 2]})

labels = list(LAGS_DAYS.keys())
vals = [results[l]["autocorr"] for l in labels]
bar_colors = [PAL[0] if l == HEADLINE_LAG else GRAY for l in labels]
ax1.bar(labels, vals, color=bar_colors)
ax1.axhline(SUPPORT_THRESHOLD, color=PAL[7] if len(PAL) > 7 else "red", linestyle="--", linewidth=1.3,
            label=f"supported/refuted line: {SUPPORT_THRESHOLD}")
for i, v in enumerate(vals):
    ax1.text(i, v + 0.02 if v >= 0 else v - 0.04, f"{v:.3f}", ha="center", fontsize=9)
ax1.set_ylabel("autocorrelation")
ax1.set_title("ACF by lag (BTC, explore)", fontsize=11)
ax1.legend(loc="lower right", fontsize=8)
ax1.set_ylim(min(0, min(vals) - 0.1), max(1.0, max(vals) + 0.15))

ax2.plot(monthly_display.index, monthly_display["autocorr"], color=PAL[0], marker="o", markersize=4,
         label="monthly 1-day-lag autocorrelation (n>=50 pairs)")
ax2.axhline(autocorr_1d, color=GRAY, linestyle="--", linewidth=1.3,
            label=f"explore pooled: {autocorr_1d:.3f}")
ax2.axhline(SUPPORT_THRESHOLD, color=PAL[7] if len(PAL) > 7 else "red", linestyle=":", linewidth=1.1,
            label=f"threshold: {SUPPORT_THRESHOLD}")
ax2.set_ylabel("1-day autocorrelation")
ax2.set_xlabel("month (explore window)")
ax2.set_title("Monthly stability, count_long_short_ratio (no 2022 blackout on this column)", fontsize=11)
ax2.legend(loc="lower left", fontsize=8, framealpha=0.9)

fig.suptitle(
    f"C1.3 {verdict}: count_long_short_ratio 1-day autocorr = {autocorr_1d:.3f} "
    f"(n={n_matched:,} pairs, threshold {SUPPORT_THRESHOLD}) -- 'slow-moving stock' premise",
    fontsize=12, fontweight="bold", y=1.02
)
fig.tight_layout()

os.makedirs("plots", exist_ok=True)
plot_path = os.path.join("plots", "cell_C1.3_count_ratio_raw_level_autocorrelation.png")
fig.savefig(plot_path, bbox_inches="tight")
plt.close(fig)
print(f"[plot] {plot_path}")

# ---------------------------------------------------------------------------
# summary table for the report
# ---------------------------------------------------------------------------
summary = pd.DataFrame([
    {"lag": l, "lag_days": results[l]["lag_days"], "n_pairs": results[l]["n_pairs"],
     "autocorr": results[l]["autocorr"]}
    for l in labels
])
print("\nSummary across lags:")
print(summary.to_string(index=False))

summary.to_csv("cell_C1.3_results.csv", index=False)
monthly.to_csv("cell_C1.3_monthly_autocorr.csv")

print(f"\nraw non-null bars in explore: {n_raw_nonnull_explore:,} of {len(raw_explore):,} "
      f"({n_raw_nonnull_explore / len(raw_explore) * 100:.2f}%)")
print(f"valid 1-day lag-pairs in explore: {n_matched:,}")
print(f"\nVERDICT: {verdict} -- {reason}")
