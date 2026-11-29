"""cell_C4.4 -- EDA: attribution, does sum_open_interest (contracts) diverge enough from
sum_open_interest_value (USD) in this sample to justify using the coin-denominated column at all.

Sub-claim (SUBCLAIMS.md, C4.4): "Confirm sum_open_interest (contracts) diverges enough from
sum_open_interest_value (USD) in this sample to justify using the coin-denominated column at all --
compute their correlation on explore."

Falsified if: correlation between the two 24h-RoC series >0.95.

See cell_C4.4_rule.md for the full pre-registered decision rule (written before this file).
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
CELL = "C4.4"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")

# ---------------------------------------------------------------------------
# Load. Every load through the guard.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL,
             cols=["sum_open_interest", "sum_open_interest_value"], with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)]
oi_c = explore["sum_open_interest"].astype(float)
oi_v = explore["sum_open_interest_value"].astype(float)

n_bars_total = len(explore)

# ---------------------------------------------------------------------------
# Known defect (DATA_CARD.md / cell_C4.1_report.md): sum_open_interest reads exactly 0.0 on 127
# BTC bars across 3 dated episodes -- a confirmed upstream pull artifact, not a real reading.
# Handling (decided in cell_C4.4_rule.md BEFORE this code ran): null out (set NaN) any bar where
# EITHER column reads exactly 0.0, on BOTH columns, before computing any RoC. This keeps a zero
# from ever entering a ratio or a log, on either series, and NaN propagates through the shifted
# RoC automatically.
# ---------------------------------------------------------------------------
zero_c = np.isclose(oi_c, 0.0, atol=1e-12)
zero_v = np.isclose(oi_v, 0.0, atol=1e-12)
n_zero_c = int(zero_c.sum())
n_zero_v = int(zero_v.sum())
n_zero_either = int((zero_c | zero_v).sum())
n_zero_both = int((zero_c & zero_v).sum())

either_zero = zero_c | zero_v
oi_c_clean = oi_c.mask(either_zero)
oi_v_clean = oi_v.mask(either_zero)

print("=" * 78)
print(f"CELL {CELL} -- sum_open_interest vs sum_open_interest_value RoC correlation, "
      f"BTC, explore ({EXPLORE_START.date()} -> {EXPLORE_END.date()})")
print("=" * 78)
print(f"bars in explore window: {n_bars_total:,}")
print(f"sum_open_interest coverage (non-missing): {oi_c.notna().mean()*100:.3f}%")
print(f"sum_open_interest_value coverage (non-missing): {oi_v.notna().mean()*100:.3f}%")
print()
print("Zero-level defect check (raw levels, exact 0.0):")
print(f"  sum_open_interest exact-zero bars:       {n_zero_c}")
print(f"  sum_open_interest_value exact-zero bars: {n_zero_v}")
print(f"  either column exact-zero (nulled on both): {n_zero_either}")
print(f"  both columns exact-zero simultaneously:    {n_zero_both}")

# ---------------------------------------------------------------------------
# Causal rate-of-change at three lookbacks (5-min bars): 1h=12, 4h=48, 24h=288.
# RoC_t = X_t / X_{t-n} - 1. No centering, no smoothing. 24h is the headline
# (inherits C4's own PIT choice per SUBCLAIMS.md); 1h/4h are robustness-only.
# ---------------------------------------------------------------------------
LOOKBACKS = {"1h": 12, "4h": 48, "24h": 288}

results = {}
for label, n in LOOKBACKS.items():
    roc_c = oi_c_clean / oi_c_clean.shift(n) - 1.0
    roc_v = oi_v_clean / oi_v_clean.shift(n) - 1.0
    both_finite = np.isfinite(roc_c) & np.isfinite(roc_v)
    n_finite = int(both_finite.sum())
    if n_finite > 1:
        corr = float(np.corrcoef(roc_c[both_finite], roc_v[both_finite])[0, 1])
    else:
        corr = float("nan")
    results[label] = {"lookback_bars": n, "n_finite": n_finite, "pearson_corr": corr}

res_df = pd.DataFrame(results).T
res_df.index.name = "lookback"

headline = results["24h"]
n_finite_24h = headline["n_finite"]
corr_24h = headline["pearson_corr"]

# Context only, not decided on: raw-level correlation (two co-trending non-stationary series --
# skills/14c-eda.md's standing caution against deciding on levels applies).
level_both_finite = oi_c_clean.notna() & oi_v_clean.notna()
level_corr = float(np.corrcoef(oi_c_clean[level_both_finite], oi_v_clean[level_both_finite])[0, 1])

print()
print("Rate-of-change correlation by lookback (1h/4h robustness-only, 24h = headline):")
print(res_df.to_string())
print()
print(f"Context only (not decided on): raw-LEVEL Pearson corr = {level_corr:.6f} "
      f"(n={int(level_both_finite.sum()):,})")
print()
print(f"HEADLINE (24h): n_finite = {n_finite_24h:,}")
print(f"HEADLINE (24h): pearson_corr = {corr_24h:.6f}  (threshold: refuted if >0.95)")

# ---------------------------------------------------------------------------
# Decision rule (copied from cell_C4.4_rule.md, written before this code)
# ---------------------------------------------------------------------------
if n_finite_24h < 500:
    verdict = "INCONCLUSIVE"
    reason = (f"n_finite={n_finite_24h} < 500 -- too few paired, finite 24h-RoC observations "
              f"survive the zero-level nulling to trust a correlation estimate.")
elif corr_24h > 0.95:
    verdict = "REFUTED"
    reason = (f"24h-RoC correlation = {corr_24h:.4f} > 0.95 -- the two OI series move in "
              f"near-lockstep at this lookback in this sample; the column choice is moot here.")
else:
    verdict = "SUPPORTED"
    reason = (f"24h-RoC correlation = {corr_24h:.4f} <= 0.95 -- the two OI series diverge enough "
              f"in this sample that the coin-denominated column choice has real teeth.")

print()
print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

res_df.to_csv(
    r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C4.4_results.csv")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
roc_c_24h = oi_c_clean / oi_c_clean.shift(288) - 1.0
roc_v_24h = oi_v_clean / oi_v_clean.shift(288) - 1.0
both_finite_24h = np.isfinite(roc_c_24h) & np.isfinite(roc_v_24h)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
x = roc_c_24h[both_finite_24h]
y = roc_v_24h[both_finite_24h]
# clip for display only; correlation above is computed on the unclipped, jointly-finite series
lo_x, hi_x = x.quantile(0.001), x.quantile(0.999)
lo_y, hi_y = y.quantile(0.001), y.quantile(0.999)
ax.scatter(x.clip(lo_x, hi_x), y.clip(lo_y, hi_y), s=2, alpha=0.15, color="steelblue")
lims = [min(lo_x, lo_y), max(hi_x, hi_y)]
ax.plot(lims, lims, color="red", linewidth=1, linestyle="--", label="y=x")
ax.set_xlabel("24h RoC, sum_open_interest (contracts)")
ax.set_ylabel("24h RoC, sum_open_interest_value (USD)")
ax.set_title(f"pearson r = {corr_24h:.4f}  (n={n_finite_24h:,})")
ax.legend(loc="upper left", fontsize=8)

ax = axes[1]
sample_c = roc_c_24h[both_finite_24h].iloc[::48]
sample_v = roc_v_24h[both_finite_24h].iloc[::48]
ax.plot(sample_c.index, sample_c.values, color="steelblue", linewidth=0.6, label="contracts (RoC)")
ax.plot(sample_v.index, sample_v.values, color="darkorange", linewidth=0.6, alpha=0.8, label="USD (RoC)")
ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":")
ax.set_xlabel("time")
ax.set_ylabel("24h RoC")
ax.set_title("both series over explore (thinned to ~4h)")
ax.legend(loc="upper left", fontsize=8)

fig.suptitle(
    f"C4.4: OI-contracts vs OI-USD 24h RoC {verdict} to diverge "
    f"(r={corr_24h:.3f}, threshold 0.95)",
    fontsize=11,
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

out_path = (r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots"
            r"\cell_C4.4_oi_contracts_vs_usd_roc.png")
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")
