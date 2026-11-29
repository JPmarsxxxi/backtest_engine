"""
cell_C5.1 — C5 existence check: does sum_taker_long_short_vol_ratio have genuine bar-to-bar
variance, and does a naive forward-fill through its ~14% BTC missingness flip the sign of its
relationship with forward return relative to excluding the missing bars?

Rule pre-registered in cell_C5.1_rule.md BEFORE this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "notebooks/ea01_crypto"
CELL = "C5.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")

NOISE_FLOOR = 0.005
MIN_N = 2000
DISTINCT_FLOOR = 50
STUCK_SHARE_REFUTE = 0.50

# ---------------------------------------------------------------------------
# Load — everything through the guard
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_taker_long_short_vol_ratio"], with_funding=False)
df = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)]

ratio = df["sum_taker_long_short_vol_ratio"].astype(float)

# ---------------------------------------------------------------------------
# PART A — genuine bar-to-bar variance on the raw, non-missing series
# ---------------------------------------------------------------------------
non_missing = ratio.dropna()
n_bars_total = len(ratio)
coverage = float(ratio.notna().mean())

n_distinct = int(non_missing.nunique())
std_raw = float(non_missing.std())

# stuck-repeat share: fraction of non-missing bars equal to the PRECEDING non-missing bar's value
prev_non_missing = non_missing.shift(1)
is_stuck = np.isclose(non_missing.values, prev_non_missing.values, rtol=0, atol=1e-12)
is_stuck[0] = False  # first non-missing bar has no predecessor to compare to
stuck_share = float(is_stuck[1:].mean()) if len(is_stuck) > 1 else float("nan")

part_a_pass = (n_distinct >= DISTINCT_FLOOR) and (stuck_share < STUCK_SHARE_REFUTE) and (std_raw > 0)

print("=" * 78)
print(f"CELL {CELL} -- sum_taker_long_short_vol_ratio existence check, BTC, explore "
      f"({EXPLORE_START.date()} -> {EXPLORE_END.date()})")
print("=" * 78)
print("PART A -- genuine bar-to-bar variance (non-missing bars only)")
print(f"  bars in explore window: {n_bars_total:,}")
print(f"  coverage (non-missing): {coverage*100:.3f}%   (card: BTC 86.06% in full discovery)")
print(f"  distinct non-missing values: {n_distinct:,}  (floor: >= {DISTINCT_FLOOR})")
print(f"  std (raw, non-missing): {std_raw:.6f}")
print(f"  stuck-repeat share (equals immediately preceding non-missing bar): {stuck_share*100:.3f}%  "
      f"(refute if >= {STUCK_SHARE_REFUTE*100:.0f}%)")
print(f"  PART A: {'PASS' if part_a_pass else 'FAIL'}")
print()

# ---------------------------------------------------------------------------
# PART B — missingness-bias check: EXCLUDED vs naive-FILLED, at all 4 pre-registered horizons
# ---------------------------------------------------------------------------
HORIZONS = {"5min": 1, "15min": 3, "30min": 6, "60min": 12}

ratio_filled = ratio.ffill()  # naive, unlimited forward-fill -- the worst case the claim describes

rows = []
for label, h in HORIZONS.items():
    fwd = G.forward_return(df, "bar_close", "bar_close", h, RUN, CELL, entry_lag=1)

    for treatment, series in [("excluded", ratio), ("filled", ratio_filled)]:
        xy = pd.concat([series.rename("x"), fwd.rename("y")], axis=1).dropna()
        n = len(xy)
        if n >= 2:
            rho, p = stats.spearmanr(xy["x"], xy["y"])
            t = rho * np.sqrt((n - 2) / (1 - rho**2)) if abs(rho) < 1 else np.inf
        else:
            rho, p, t = np.nan, np.nan, np.nan
        rows.append({"horizon": label, "bars": h, "treatment": treatment,
                     "n": n, "rho": rho, "t": t, "p": p})

results = pd.DataFrame(rows)
print("PART B -- Spearman rho, ratio vs forward return, EXCLUDED vs naive-FILLED, by horizon")
print(results.to_string(index=False))
print()

# per-horizon sign comparison, respecting noise floor and n floor
flip_rows = []
for label in HORIZONS:
    exc = results[(results.horizon == label) & (results.treatment == "excluded")].iloc[0]
    fil = results[(results.horizon == label) & (results.treatment == "filled")].iloc[0]
    both_n_ok = (exc.n >= MIN_N) and (fil.n >= MIN_N)
    both_above_floor = (abs(exc.rho) >= NOISE_FLOOR) and (abs(fil.rho) >= NOISE_FLOOR)
    meaningful = both_n_ok and both_above_floor
    flipped = meaningful and (np.sign(exc.rho) != np.sign(fil.rho))
    flip_rows.append({"horizon": label, "rho_excluded": exc.rho, "rho_filled": fil.rho,
                       "n_excluded": exc.n, "n_filled": fil.n,
                       "meaningful": meaningful, "flipped": flipped})

flip_df = pd.DataFrame(flip_rows)
print("Per-horizon sign comparison (meaningful = both treatments clear noise floor 0.005 and n floor 2000):")
print(flip_df.to_string(index=False))
print()

meaningful_rows = flip_df[flip_df.meaningful]
any_flip = bool(meaningful_rows["flipped"].any()) if len(meaningful_rows) else False
n_meaningful = len(meaningful_rows)

# ---------------------------------------------------------------------------
# Decision rule (copied from cell_C5.1_rule.md, written before this code)
# ---------------------------------------------------------------------------
if not part_a_pass:
    verdict = "REFUTED"
    reason = (f"Part A failed: distinct={n_distinct} (floor {DISTINCT_FLOOR}), "
              f"stuck_share={stuck_share*100:.2f}% (refute >= {STUCK_SHARE_REFUTE*100:.0f}%), "
              f"std={std_raw:.6f}. The column does not have genuine bar-to-bar variance.")
elif n_meaningful == 0:
    verdict = "INCONCLUSIVE"
    reason = ("Part A passed, but every one of the 4 horizons has at least one treatment below the "
              f"noise floor ({NOISE_FLOOR}) or n floor ({MIN_N}) -- no horizon offers a meaningful "
              "sign comparison either way.")
elif any_flip:
    verdict = "REFUTED"
    flipped_at = flip_df[flip_df.flipped]["horizon"].tolist()
    reason = (f"Sign flips between excluded and naive-filled treatments at horizon(s) {flipped_at} "
              f"(of {n_meaningful} meaningfully-estimated horizons) -- naive forward-fill through the "
              f"missingness changes the headline sign, exactly the falsification condition.")
else:
    verdict = "SUPPORTED"
    reason = (f"Part A passed (distinct={n_distinct}, stuck_share={stuck_share*100:.2f}%, "
              f"std={std_raw:.6f}). Part B: sign agrees between excluded and naive-filled treatments "
              f"at all {n_meaningful} meaningfully-estimated horizon(s) out of 4.")

print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
sample = non_missing.sample(min(20000, len(non_missing)), random_state=0).sort_index()
lo, hi = non_missing.quantile(0.001), non_missing.quantile(0.999)
ax.hist(non_missing.clip(lo, hi), bins=200, color="steelblue", edgecolor="none")
ax.set_xlabel("sum_taker_long_short_vol_ratio (non-missing bars, BTC, explore)")
ax.set_ylabel("count")
ax.set_title(f"{n_distinct:,} distinct values, {stuck_share*100:.2f}% stuck-repeat")

ax = axes[1]
x = np.arange(len(HORIZONS))
width = 0.35
exc_rhos = [results[(results.horizon == h) & (results.treatment == "excluded")]["rho"].iloc[0]
            for h in HORIZONS]
fil_rhos = [results[(results.horizon == h) & (results.treatment == "filled")]["rho"].iloc[0]
            for h in HORIZONS]
ax.bar(x - width/2, exc_rhos, width, label="missing-excluded", color="#1f77b4")
ax.bar(x + width/2, fil_rhos, width, label="naive-filled", color="#d62728")
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(NOISE_FLOOR, color="gray", linestyle="--", linewidth=0.6)
ax.axhline(-NOISE_FLOOR, color="gray", linestyle="--", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(list(HORIZONS.keys()))
ax.set_xlabel("forward-return horizon")
ax.set_ylabel("Spearman rho")
ax.legend(fontsize=8)
ax.set_title("excluded vs naive-filled, by horizon")

fig.suptitle(
    f"C5.1 {verdict}: raw ratio has genuine variance "
    f"({n_distinct:,} distinct, {stuck_share*100:.1f}% stuck) and naive fill "
    f"{'flips' if any_flip else 'does not flip'} sign at any meaningfully-estimated horizon",
    fontsize=10.5,
)
fig.tight_layout(rect=[0, 0, 1, 0.92])

out_path = (r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots"
            r"\cell_C5.1_variance_and_fillbias.png")
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")

results.to_csv(
    r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C5.1_results.csv",
    index=False)
