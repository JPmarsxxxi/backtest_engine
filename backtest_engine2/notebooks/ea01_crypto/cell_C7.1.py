"""cell_C7.1 -- EDA: existence of 12h sum_open_interest RoC + causality audit of the forward
4h realized-vol construction (BTC, explore).

Sub-claim (SUBCLAIMS.md, C7.1): "12h sum_open_interest RoC has genuine variance (same check as
C4.1, reused parameter) and forward 4h realized volatility (from o/h/l/c) is computed causally
(using only information up to the forecast point, no centered vol)."

Falsified if: RoC dominated by exact-zero reads (>20%), OR realized-vol construction found to use
any bar beyond the causal window.

See cell_C7.1_rule.md for the full pre-registered decision rule (written before this file).
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "notebooks/ea01_crypto"
CELL = "C7.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")

ROC_LOOKBACK_BARS = 144   # 12h @ 5-min bars -- pre-registered for C7
VOL_HORIZON_BARS = 48     # 4h @ 5-min bars -- pre-registered for C7
ENTRY_LAG = 1

# ---------------------------------------------------------------------------
# Load. Every load through the guard.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_open_interest", "o", "h", "l", "c"], with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)].copy()
n_bars_total = len(explore)

# ===========================================================================
# PART A -- OI 12h RoC existence (same check as C4.1, reused, lookback=12h)
# ===========================================================================
oi = explore["sum_open_interest"].astype(float)
coverage = float(oi.notna().mean())

roc_12h = oi / oi.shift(ROC_LOOKBACK_BARS) - 1.0
finite_roc = roc_12h[np.isfinite(roc_12h)]
n_finite = len(finite_roc)
n_exact_zero = int(np.isclose(finite_roc, 0.0, atol=1e-12).sum())
Z_12h = round(n_exact_zero / n_finite * 100, 3) if n_finite else float("nan")
std_12h = float(finite_roc.std()) if n_finite else float("nan")

part_a_pass = (coverage >= 0.50) and (Z_12h <= 20.0) and (std_12h > 0)

# ===========================================================================
# PART B -- forward 4h realized-vol causality audit
# ===========================================================================
logc = np.log(explore["bar_close"].astype(float))
ret5 = logc.diff()          # ret5.iloc[i] = logc[i] - logc[i-1] : the bar ending at position i's return
sq = ret5 ** 2

# Vectorized construction (see rule file):
# S[j] = sum_{m=j-H+1}^{j} sq[m]   (trailing rolling sum, H=VOL_HORIZON_BARS)
# fwd_rv[i] = sqrt( S[i + entry_lag + H] )  -> sums sq[m] for m in [i+entry_lag+1, i+entry_lag+H]
S = sq.rolling(VOL_HORIZON_BARS).sum()
fwd_rv_sq = S.shift(-(ENTRY_LAG + VOL_HORIZON_BARS))
fwd_rv = np.sqrt(fwd_rv_sq)
fwd_rv.name = "fwd_rv_4h"

n_pos = len(explore)
pos_of = {ts: i for i, ts in enumerate(explore.index)}  # only used for the manual audit sample

# --- construction assertion: earliest bar position used must be > i + ENTRY_LAG (never <=) ---
# By construction, S[j] with j = i + ENTRY_LAG + H sums sq[m] for m = j-H+1 .. j
# = (i+ENTRY_LAG+1) .. (i+ENTRY_LAG+H). Earliest index used is i+ENTRY_LAG+1, which is
# strictly > i+ENTRY_LAG for every i by construction (algebraic identity, not sampled).
earliest_offset = ENTRY_LAG + 1   # earliest bar position used, relative to i, algebraically
construction_assertion_holds = earliest_offset > ENTRY_LAG  # trivially true if code matches formula;
# the real check is whether the CODE implements what the formula says -- verified by the manual
# loop cross-check below, which recomputes fwd_rv independently, position by position.

# --- manual loop cross-check on a random sample of rows ---
rng = np.random.default_rng(20230320)
valid_positions = np.where(np.isfinite(fwd_rv.values))[0]
sample_n = min(500, len(valid_positions))
sample_positions = rng.choice(valid_positions, size=sample_n, replace=False)

sq_arr = sq.values
mismatches = 0
max_abs_diff = 0.0
earliest_used_offsets = []
for i in sample_positions:
    lo = i + ENTRY_LAG + 1               # inclusive, earliest bar position used
    hi = i + ENTRY_LAG + VOL_HORIZON_BARS  # inclusive, latest bar position used
    earliest_used_offsets.append(lo - i)  # should always be ENTRY_LAG + 1
    manual_sq_sum = np.nansum(sq_arr[lo:hi + 1]) if hi < n_pos else np.nan
    if hi >= n_pos:
        continue
    manual_rv = np.sqrt(manual_sq_sum)
    vec_rv = fwd_rv.values[i]
    diff = abs(manual_rv - vec_rv)
    max_abs_diff = max(max_abs_diff, diff)
    if diff > 1e-10:
        mismatches += 1

audit_checked_n = len([1 for i in sample_positions if i + ENTRY_LAG + VOL_HORIZON_BARS < n_pos])
earliest_offset_ok = all(o == ENTRY_LAG + 1 for o in earliest_used_offsets)

part_b_pass = (mismatches == 0) and earliest_offset_ok and construction_assertion_holds

# --- informational: bar-to-bar time-gap distribution (wall-clock grid uniformity) ---
gaps = explore.index.to_series().diff().dropna()
gap_5min_pct = float((gaps == pd.Timedelta(minutes=5)).mean() * 100)
n_gap_anomalies = int((gaps != pd.Timedelta(minutes=5)).sum())

# ===========================================================================
# Overall verdict
# ===========================================================================
if coverage < 0.50:
    verdict = "INCONCLUSIVE"
    reason = (f"sum_open_interest coverage in explore is only {coverage*100:.2f}% (<50%) -- "
              f"12h RoC cannot be computed on enough of the window to answer Part A meaningfully.")
elif (not part_a_pass) and (not part_b_pass):
    verdict = "REFUTED"
    reason = (f"BOTH parts fail: Part A Z_12h={Z_12h:.3f}% (>20% threshold), AND Part B audit found "
              f"{mismatches} mismatches / earliest-offset-ok={earliest_offset_ok}.")
elif not part_a_pass:
    verdict = "REFUTED"
    reason = f"Part A fails: Z_12h={Z_12h:.3f}% of 12h-RoC observations are exactly 0.000 (>20% threshold)."
elif not part_b_pass:
    verdict = "REFUTED"
    reason = (f"Part B fails: causality audit found {mismatches} mismatch(es) out of {audit_checked_n} "
              f"sampled rows (tol 1e-10), earliest-offset-ok={earliest_offset_ok}.")
else:
    verdict = "SUPPORTED"
    reason = (f"Part A: Z_12h={Z_12h:.3f}% (<=20%), std={std_12h:.6f} (>0). "
              f"Part B: {mismatches}/{audit_checked_n} sampled rows mismatched (tol 1e-10), "
              f"earliest-offset-ok={earliest_offset_ok} for all sampled rows.")

print("=" * 78)
print(f"CELL {CELL} -- 12h OI RoC existence + forward-vol causality audit, BTC, explore "
      f"({EXPLORE_START.date()} -> {EXPLORE_END.date()})")
print("=" * 78)
print(f"bars in explore window: {n_bars_total:,}")
print(f"sum_open_interest coverage (non-missing): {coverage*100:.3f}%")
print()
print("--- PART A: 12h OI RoC ---")
print(f"n finite RoC obs: {n_finite:,}")
print(f"exact-zero count: {n_exact_zero:,}  ->  Z_12h = {Z_12h}%  (threshold: refuted if >20%)")
print(f"std(12h RoC) = {std_12h:.6f}")
print(f"Part A pass: {part_a_pass}")
print()
print("--- PART B: forward 4h realized-vol causality audit ---")
print(f"sampled rows checked (with full 4h window inside sample): {audit_checked_n}")
print(f"mismatches vs manual loop (tol 1e-10): {mismatches}")
print(f"max abs diff observed: {max_abs_diff:.3e}")
print(f"earliest bar-position offset used, relative to signal bar: always {ENTRY_LAG + 1} "
      f"(entry_lag={ENTRY_LAG}) -> ok={earliest_offset_ok}")
print(f"Part B pass: {part_b_pass}")
print()
print(f"informational: bar-to-bar gap == 5min for {gap_5min_pct:.3f}% of transitions "
      f"({n_gap_anomalies:,} anomalous gaps out of {len(gaps):,}) -- affects wall-clock label "
      f"accuracy of '12h'/'4h', not causality")
print()
print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
lo_q, hi_q = finite_roc.quantile(0.001), finite_roc.quantile(0.999)
clipped = finite_roc.clip(lo_q, hi_q)
ax.hist(clipped, bins=200, color="steelblue", edgecolor="none")
ax.axvline(0.0, color="red", linewidth=1, linestyle="--")
ax.set_xlabel("12h RoC of sum_open_interest (BTC, explore)")
ax.set_ylabel("count")
ax.set_title(f"{Z_12h:.2f}% of bars exactly 0.000 (Part A)")

ax = axes[1]
finite_rv = fwd_rv[np.isfinite(fwd_rv)]
lo_q2, hi_q2 = finite_rv.quantile(0.001), finite_rv.quantile(0.999)
sample_rv = finite_rv.clip(lo_q2, hi_q2).iloc[::48]
ax.plot(sample_rv.index, sample_rv.values, color="darkorange", linewidth=0.6)
ax.set_xlabel("time")
ax.set_ylabel("forward 4h realized vol")
ax.set_title(f"causality audit: {mismatches}/{audit_checked_n} mismatches (Part B)")

fig.suptitle(
    f"C7.1: 12h OI RoC existence + 4h fwd-vol causality -- {verdict} "
    f"(Z={Z_12h:.2f}% zeros, audit mismatches={mismatches})",
    fontsize=11,
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

out_path = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C7.1_oi_roc_and_vol_audit.png"
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")
