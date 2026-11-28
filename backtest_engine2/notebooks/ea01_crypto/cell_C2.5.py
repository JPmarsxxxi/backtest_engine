"""cell_C2.5 -- EDA: formal coverage-matched bar count, explore vs confirm, C2's coverage gate.

Sub-claim (SUBCLAIMS.md, C2.5): Formal count of coverage-matched bars (both columns present) inside
explore and confirm separately -- this must be reported before any other C2 row is read as
conclusive, given the 2022 blackout.

Decision rule (see cell_C2.5_rule.md, written before this code):
  headline construction: z-eligible coverage-matched bars (C2.1's exact construction: 7D trailing
  causal window, min_periods=288, both legs), BTC.
  supported    if confirm z-eligible n (BTC) >= 500
  refuted      if confirm z-eligible n (BTC) < 500  (C2.7 would be illustrative only)
  inconclusive if explore z-eligible n (BTC) < 500 (would mean this cell's own construction is
               broken, since C2.1 already measured explore at 151,558)

Raw non-null presence (guard.declare_split) reported as a secondary, more permissive figure.
ETH reported as context only (feeds C2.6, never this row's verdict).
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
CELL = "C2.5"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
CONFIRM_START = pd.Timestamp("2023-01-01", tz="UTC")   # = EXPLORE_END, 2022-12-31 inclusive in explore
MIN_PERIODS = 288          # ~1 day of 5-minute bars, same as cell_C2.1
WINDOW = "7D"
COLS = ["count_long_short_ratio", "sum_toptrader_long_short_ratio"]
N_FLOOR = 500


def rolling_z(s: pd.Series, window: str, min_periods: int) -> pd.Series:
    """Trailing causal z-score, time-based window ending at t. Identical construction to cell_C2.1."""
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std()
    return (s - mean) / std


def z_eligible_counts(df: pd.DataFrame, coin_label: str) -> dict:
    z_count = rolling_z(df["count_long_short_ratio"], WINDOW, MIN_PERIODS)
    z_top = rolling_z(df["sum_toptrader_long_short_ratio"], WINDOW, MIN_PERIODS)
    matched = pd.DataFrame({"z_count": z_count, "z_top": z_top}, index=df.index).dropna()

    explore_mask = matched.index < CONFIRM_START
    confirm_mask = matched.index >= CONFIRM_START
    n_explore = int(explore_mask.sum())
    n_confirm = int(confirm_mask.sum())
    print(f"[{coin_label}] z-eligible coverage-matched -- explore: {n_explore:,}  confirm: {n_confirm:,}")
    return {"matched_index": matched.index, "n_explore": n_explore, "n_confirm": n_confirm}


# ---------------------------------------------------------------------------
# BTC -- the operative test
# ---------------------------------------------------------------------------
btc = G.panel("btcusdt", RUN, CELL, cols=COLS, with_funding=False)

btc_explore_only = btc[btc.index < CONFIRM_START]
btc_confirm_only = btc[(btc.index >= CONFIRM_START)]
print(f"BTC explore rows: {len(btc_explore_only):,}  ({btc_explore_only.index.min()} -> {btc_explore_only.index.max()})")
print(f"BTC confirm rows: {len(btc_confirm_only):,}  ({btc_confirm_only.index.min()} -> {btc_confirm_only.index.max()})")

# --- secondary: raw non-null presence, via guard.declare_split (built for exactly this) ---
print("\n--- raw non-null presence (guard.declare_split, min_pct=0 so it never refuses) ---")
raw_split = G.declare_split(RUN, btc, cols=COLS, explore_end=CONFIRM_START, min_pct=0.0)
for k, v in raw_split.items():
    print(f"  {k}: rows={v['rows']:,}  raw-both-present={v['usable']:,}  ({v['usable_pct']}%)")

# also check whether the default 60% floor would have refused confirm outright -- informative either way
try:
    G.declare_split(RUN, btc, cols=COLS, explore_end=CONFIRM_START, min_pct=60.0)
    print("  (default 60% min_pct: guard.declare_split does NOT refuse)")
except G.GuardError as e:
    print(f"  (default 60% min_pct: guard.declare_split WOULD REFUSE -- {e})")

# --- headline: z-eligible coverage-matched bars ---
print("\n--- z-eligible coverage-matched (C2.1's construction: 7D trailing, min_periods=288) ---")
btc_z = z_eligible_counts(btc, "BTC")

n_explore_btc = btc_z["n_explore"]
n_confirm_btc = btc_z["n_confirm"]

# ---------------------------------------------------------------------------
# ETH -- context only, feeds C2.6, never this row's verdict
# ---------------------------------------------------------------------------
eth = G.panel("ethusdt", RUN, CELL, cols=COLS, with_funding=False)
eth_z = z_eligible_counts(eth, "ETH")
eth_raw_split = G.declare_split(RUN, eth, cols=COLS, explore_end=CONFIRM_START, min_pct=0.0)
for k, v in eth_raw_split.items():
    print(f"  ETH {k}: rows={v['rows']:,}  raw-both-present={v['usable']:,}  ({v['usable_pct']}%)")

# ---------------------------------------------------------------------------
# decision rule (BTC only)
# ---------------------------------------------------------------------------
if n_explore_btc < N_FLOOR:
    verdict = "INCONCLUSIVE"
    reason = (f"explore z-eligible n={n_explore_btc:,} < {N_FLOOR} -- contradicts C2.1's already-"
              f"established explore figure (151,558); this cell's construction needs to be re-checked")
elif n_confirm_btc < N_FLOOR:
    verdict = "REFUTED"
    reason = (f"confirm z-eligible n={n_confirm_btc:,} < {N_FLOOR} -- C2.7's confirm-eligible row "
              f"would be illustrative only, not a powered test")
else:
    verdict = "SUPPORTED"
    reason = f"confirm z-eligible n={n_confirm_btc:,} >= {N_FLOOR} -- C2.7 can attempt a real test"

print(f"\nVERDICT: {verdict}  ({reason})")

# secondary check: does raw presence disagree with z-eligible on which side of 500 confirm lands?
raw_confirm_n = raw_split["CONFIRM"]["usable"]
disagreement_flag = (raw_confirm_n >= N_FLOOR) != (n_confirm_btc >= N_FLOOR)
print(f"\nraw-presence confirm n={raw_confirm_n:,} vs z-eligible confirm n={n_confirm_btc:,} -- "
      f"{'DISAGREE on 500 floor' if disagreement_flag else 'agree on 500 floor'}")

# ---------------------------------------------------------------------------
# plot: monthly z-eligible coverage-matched bar counts, tail of explore through all of confirm
# ---------------------------------------------------------------------------
z_count_full = rolling_z(btc["count_long_short_ratio"], WINDOW, MIN_PERIODS)
z_top_full = rolling_z(btc["sum_toptrader_long_short_ratio"], WINDOW, MIN_PERIODS)
matched_full = pd.DataFrame({"z_count": z_count_full, "z_top": z_top_full}, index=btc.index).dropna()
monthly_n = matched_full.resample("MS").size()
# show the tail of explore (2022) through all of confirm
plot_window = monthly_n[monthly_n.index >= pd.Timestamp("2022-01-01", tz="UTC")]

setup()
fig, ax = plt.subplots(figsize=(9.8, 4.6))
ax.bar(plot_window.index, plot_window.values, width=20, color=PAL[0], alpha=0.85,
       label="monthly z-eligible coverage-matched bars (BTC)")
ax.axhline(N_FLOOR, color=GRAY, linestyle="--", linewidth=1.3, label=f"{N_FLOOR}-bar floor")
ax.axvline(CONFIRM_START, color=TEXT2, linestyle=":", linewidth=1.5, label="explore/confirm boundary")
ax.set_ylabel("z-eligible coverage-matched bars / month")
ax.set_xlabel("month")
title = (f"C2.5 {verdict}: confirm has {n_confirm_btc:,} coverage-matched BTC bars "
         f"(floor {N_FLOOR})")
ax.set_title(title, fontsize=12)
ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
fig.tight_layout()

import os
os.makedirs("plots", exist_ok=True)
plot_path = os.path.join("plots", "cell_C2.5_coverage_matched_explore_confirm.png")
fig.savefig(plot_path, bbox_inches="tight")
plt.close(fig)
print(f"[plot] {plot_path}")

# ---------------------------------------------------------------------------
# summary table
# ---------------------------------------------------------------------------
summary = pd.DataFrame([
    {"coin": "BTC", "window": "explore", "raw_both_present": raw_split["EXPLORE"]["usable"],
     "raw_pct": raw_split["EXPLORE"]["usable_pct"], "z_eligible": n_explore_btc},
    {"coin": "BTC", "window": "confirm", "raw_both_present": raw_split["CONFIRM"]["usable"],
     "raw_pct": raw_split["CONFIRM"]["usable_pct"], "z_eligible": n_confirm_btc},
    {"coin": "ETH", "window": "explore", "raw_both_present": eth_raw_split["EXPLORE"]["usable"],
     "raw_pct": eth_raw_split["EXPLORE"]["usable_pct"], "z_eligible": eth_z["n_explore"]},
    {"coin": "ETH", "window": "confirm", "raw_both_present": eth_raw_split["CONFIRM"]["usable"],
     "raw_pct": eth_raw_split["CONFIRM"]["usable_pct"], "z_eligible": eth_z["n_confirm"]},
])
print("\nSummary table:")
print(summary.to_string(index=False))
summary.to_csv("cell_C2.5_results.csv", index=False)
print("\n[saved] cell_C2.5_results.csv")
