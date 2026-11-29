"""Diagnostic-only re-run for cell_C2.1, investigating the December 2022 monthly figure flagged by
verification. NOT a new sub-claim measurement, NOT a rule file -- reuses the exact pre-registered
C2.1 construction (7D trailing causal z, min_periods=288) and drills into the Dec-2022 sub-window
to find why the original report's 82.5% disagrees with a verifier's independent 78.30% (n=4,710).
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import guard as G
import numpy as np
import pandas as pd

RUN = "notebooks/ea01_crypto"
CELL = "C2.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")
MIN_PERIODS = 288
WINDOW = "7D"

df = G.panel("btcusdt", RUN, CELL,
             cols=["count_long_short_ratio", "sum_toptrader_long_short_ratio"],
             with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index < EXPLORE_END)].copy()
raw_count = explore["count_long_short_ratio"]
raw_top = explore["sum_toptrader_long_short_ratio"]

# --- coverage transition around Nov-Dec 2022 ---
window = explore.loc["2022-11-01":"2022-12-31"]
top_nonnull = window["sum_toptrader_long_short_ratio"].notna()
print("=== sum_toptrader_long_short_ratio coverage, daily, Nov-Dec 2022 ===")
daily_cov = top_nonnull.resample("D").mean() * 100
print(daily_cov.to_string())

# find first bar of the recovery
recovery_start = top_nonnull[top_nonnull].index.min() if top_nonnull.any() else None
# find the last bar of the pre-recovery gap that is inside this window
gap_end_candidates = top_nonnull[(top_nonnull.index < recovery_start)]
print(f"\nLast non-null bar for sum_toptrader before recovery run (within Nov window shown): "
      f"{raw_top.loc[:recovery_start].last_valid_index() if recovery_start is not None else 'n/a'}")
print(f"First non-null bar of the recovery (>= Nov 1): {recovery_start}")


def rolling_z(s, window, min_periods):
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std()
    return (s - mean) / std


z_count = rolling_z(raw_count, WINDOW, MIN_PERIODS)
z_top = rolling_z(raw_top, WINDOW, MIN_PERIODS)

matched = pd.DataFrame({"z_count": z_count, "z_top": z_top}).dropna()
sign_count = np.sign(matched["z_count"])
sign_top = np.sign(matched["z_top"])
disagree = (sign_count != sign_top) & (sign_count != 0) & (sign_top != 0)

# first z-eligible bar for sum_toptrader leg specifically (min_periods satisfied)
top_roll_count = raw_top.rolling(WINDOW, min_periods=MIN_PERIODS).count()
first_eligible_top = top_roll_count[top_roll_count >= MIN_PERIODS].index.min()
print(f"\nFirst bar where the trailing 7D window has >=288 non-null sum_toptrader obs "
      f"(z_top first becomes defined): {first_eligible_top}")

dec = disagree.loc["2022-12-01":"2022-12-31 23:59:59"]
print(f"\nDecember 2022 z-eligible (coverage-matched) bars: n={len(dec)}")
print(f"December 2022 disagreement rate (full month, as originally computed): {dec.mean()*100:.2f}%")
print(f"December window actually spans: {dec.index.min()} -> {dec.index.max()}")

# Reproduce the monthly resample exactly as the original cell did (resample('MS') on the FULL
# disagree series computed above, then slice Dec 2022 row)
monthly = disagree.astype(float).resample("MS").agg(["mean", "count"])
monthly.columns = ["disagreement_rate", "n"]
dec_row = monthly.loc["2022-12-01"]
print(f"\nOriginal cell's monthly-resample method, Dec-2022 row: "
      f"n={int(dec_row['n'])}  rate={dec_row['disagreement_rate']*100:.2f}%")

# Now bucket December into "transient" (first N days after recovery) vs "settled" to see if the
# verifier's 78.30% / n=4710 corresponds to a different sub-slice (e.g. excluding the first day or
# two of the recovery transient, or a different min_periods convention).
print("\n=== December 2022 disagreement rate by day (z-eligible bars only) ===")
dec_by_day = pd.DataFrame({"disagree": dec.astype(float)})
daily = dec_by_day.resample("D").agg(["mean", "count"])
daily.columns = ["rate", "n"]
print(daily.to_string())

# Check: does day-1 of eligibility (2022-12-15, per the verifier's diagnosis) show an unusual
# spike relative to the rest of the month? Compare first 24h of eligibility vs remainder.
if first_eligible_top is not None:
    cutoff = first_eligible_top + pd.Timedelta(hours=24)
    first_day = dec[dec.index < cutoff]
    rest = dec[dec.index >= cutoff]
    print(f"\nFirst 24h after z_top becomes eligible ({first_eligible_top} -> {cutoff}): "
          f"n={len(first_day)}  disagreement={first_day.mean()*100:.2f}%")
    print(f"Remainder of December ({cutoff} -> end of Dec): "
          f"n={len(rest)}  disagreement={rest.mean()*100:.2f}%")

# Also check exact bar count discrepancy: verifier reports n=4,710 for December; what n does using
# min_periods on a *count basis* (row-count window) vs the time-based '7D' rolling window produce,
# and does using row-based window (2016 bars = 7*288) instead of calendar-time '7D' change eligibility
# count materially in December specifically (this window has been sparse recently, so a time-based
# window may span more/fewer raw rows than a row-count window would)?
raw_top_count_in_window_time = raw_top.rolling(WINDOW, min_periods=1).count()
raw_top_count_in_window_rows = raw_top.rolling(288 * 7, min_periods=1).count()
print("\nSanity: row-count vs time-based rolling count of raw non-null sum_toptrader values agree "
      "everywhere except where the underlying bar spacing itself has gaps (both should match here "
      "since bars are regular 5-min):")
diff = (raw_top_count_in_window_time - raw_top_count_in_window_rows).abs()
print(f"max abs diff between time-based and row-based non-null counts (whole explore): {diff.max()}")
