"""cell_C4.1 -- EDA: existence of sum_open_interest 24h rate-of-change (BTC, explore).

Sub-claim (SUBCLAIMS.md, C4.1): "sum_open_interest 24h rate-of-change is nonzero-variance and not
a step function (i.e., it actually moves smoothly enough to bucket, not dominated by data-pull
artifacts)."

Falsified if: >20% of 24h-RoC observations are exactly 0.000.

See cell_C4.1_rule.md for the full pre-registered decision rule (written before this file).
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
CELL = "C4.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")

# ---------------------------------------------------------------------------
# Load. Every load through the guard.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_open_interest"], with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)]
oi = explore["sum_open_interest"].astype(float)

n_bars_total = len(oi)
coverage = float(oi.notna().mean())

# ---------------------------------------------------------------------------
# Causal rate-of-change at three lookbacks (5-min bars): 1h=12, 4h=48, 24h=288.
# RoC_t = OI_t / OI_{t-n} - 1. No centering, no smoothing. 24h is the headline
# (pre-registered per SUBCLAIMS.md's PIT table for C4); 1h/4h are robustness-only.
# ---------------------------------------------------------------------------
LOOKBACKS = {"1h": 12, "4h": 48, "24h": 288}

results = {}
for label, n in LOOKBACKS.items():
    roc = oi / oi.shift(n) - 1.0
    finite = roc[np.isfinite(roc)]
    n_finite = len(finite)
    n_exact_zero = int(np.isclose(finite, 0.0, atol=1e-12).sum())
    frac_zero = n_exact_zero / n_finite if n_finite else float("nan")
    std = float(finite.std()) if n_finite else float("nan")
    results[label] = {
        "lookback_bars": n,
        "n_finite": n_finite,
        "n_exact_zero": n_exact_zero,
        "frac_exact_zero_pct": round(frac_zero * 100, 3) if n_finite else float("nan"),
        "std": std,
        "mean": float(finite.mean()) if n_finite else float("nan"),
        "p01": float(finite.quantile(0.01)) if n_finite else float("nan"),
        "p50": float(finite.quantile(0.50)) if n_finite else float("nan"),
        "p99": float(finite.quantile(0.99)) if n_finite else float("nan"),
    }

res_df = pd.DataFrame(results).T
res_df.index.name = "lookback"

headline = results["24h"]
Z = headline["frac_exact_zero_pct"]  # percent
std_24h = headline["std"]

# ---------------------------------------------------------------------------
# Decision rule (copied from cell_C4.1_rule.md, written before this code)
# ---------------------------------------------------------------------------
if coverage < 0.50:
    verdict = "INCONCLUSIVE"
    reason = (f"sum_open_interest coverage in explore is only {coverage*100:.2f}% (<50%) -- "
              f"24h RoC cannot be computed on enough of the window to answer the step-function "
              f"question, independent of what Z came out to.")
elif Z > 20.0:
    verdict = "REFUTED"
    reason = f"{Z:.3f}% of 24h-RoC observations are exactly 0.000, exceeding the 20% threshold."
elif std_24h > 0:
    verdict = "SUPPORTED"
    reason = (f"{Z:.3f}% of 24h-RoC observations are exactly 0.000 (<=20%), and the series has "
              f"nonzero variance (std={std_24h:.6f}).")
else:
    verdict = "REFUTED"
    reason = f"Z={Z:.3f}% <= 20% but std=0 (degenerate constant series)."

print("=" * 78)
print(f"CELL {CELL} -- sum_open_interest RoC existence check, BTC, explore "
      f"({EXPLORE_START.date()} -> {EXPLORE_END.date()})")
print("=" * 78)
print(f"bars in explore window: {n_bars_total:,}")
print(f"sum_open_interest coverage (non-missing) in explore: {coverage*100:.3f}%")
print()
print("Rate-of-change summary by lookback (1h/4h robustness-only, 24h = headline):")
print(res_df.to_string())
print()
print(f"HEADLINE (24h): frac exact-zero = {Z:.3f}%  (threshold: refuted if >20%)")
print(f"HEADLINE (24h): std = {std_24h:.6f}")
print()
print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
roc_24h = (oi / oi.shift(288) - 1.0)
roc_24h_finite = roc_24h[np.isfinite(roc_24h)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
# clip for display only (a handful of extreme outliers would otherwise flatten the histogram);
# the exact-zero count and std above are computed on the UNCLIPPED series.
lo, hi = roc_24h_finite.quantile(0.001), roc_24h_finite.quantile(0.999)
clipped = roc_24h_finite.clip(lo, hi)
ax.hist(clipped, bins=200, color="steelblue", edgecolor="none")
ax.axvline(0.0, color="red", linewidth=1, linestyle="--")
ax.set_xlabel("24h RoC of sum_open_interest (BTC, explore)")
ax.set_ylabel("count")
ax.set_title(f"{Z:.2f}% of bars exactly 0.000")

ax = axes[1]
sample = roc_24h_finite.iloc[::48]  # thin to ~4h spacing for a readable time series
ax.plot(sample.index, sample.values, color="steelblue", linewidth=0.6)
ax.axhline(0.0, color="red", linewidth=1, linestyle="--")
ax.set_xlabel("time")
ax.set_ylabel("24h RoC")
ax.set_title("24h RoC over explore window (thinned to ~4h)")

fig.suptitle(
    f"C4.1: sum_open_interest 24h RoC is {verdict} to be a step function "
    f"({Z:.2f}% exact zeros, threshold 20%)",
    fontsize=11,
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

out_path = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C4.1_oi_24h_roc.png"
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")
