"""
cell_C3.3 — EDA: C3 assumption check.

Sub-claim (SUBCLAIMS.md, row C3.3):
Funding is actually a real, continuously-realized cost at the size implied - sanity-check the
annualized magnitude of `funding` at its +/-1.5 sigma threshold against a plausible
position-holding cost (not a rounding/units error in how funding compounds).

Falsified if annualized funding at the +/-1.5 sigma threshold is <1%/yr (too small to plausibly
force anyone to close) or >10,000%/yr (units error).

Rule pre-registered in cell_C3.3_rule.md before this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C3.3"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")   # BTC discovery start, informational only
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

Z_THRESHOLD = 1.5            # pre-registered, claim-level PIT rule (SUBCLAIMS.md)
MIN_PERIODS_Z = 90           # ~30 days at 3 prints/day, same burn-in as cell_C3.1.py
PRINTS_PER_YEAR = 3 * 365    # 8-hourly prints, simple (non-compounded) annualization convention
LOW_BAR_PCT = 1.0            # %/yr, refuted below this
HIGH_BAR_PCT = 10_000.0      # %/yr, refuted above this (units error)
MIN_CROSSING_BARS = 30       # inconclusive below this

# ---------------------------------------------------------------------------
# 1. Load raw funding (8-hourly, BTC), discovery-clipped by the guard already.
# ---------------------------------------------------------------------------
fund_raw = G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])
print("funding raw span:", fund_raw.index.min(), "->", fund_raw.index.max(), "rows:", len(fund_raw))

f_all = fund_raw["funding"].astype(float)
print("\nunconditional raw funding stats (whole discovery series, context only):")
print(f_all.describe())

# ---------------------------------------------------------------------------
# 2. Causal expanding z-score, inclusive of current print (identical construction
#    to cell_C3.1.py: at the moment print t arrives, we know print t; no future print
#    is ever used).
# ---------------------------------------------------------------------------
exp_mean_incl = f_all.expanding(min_periods=MIN_PERIODS_Z).mean()
exp_std_incl = f_all.expanding(min_periods=MIN_PERIODS_Z).std(ddof=0)
z = (f_all - exp_mean_incl) / exp_std_incl
z = z.replace([np.inf, -np.inf], np.nan)
z.name = "funding_z_expanding"
print("\nz-funding: first valid", z.first_valid_index(), " n valid:", z.notna().sum(), "/", len(z))

# ---------------------------------------------------------------------------
# 3. Slice to EXPLORE only (funding, no panel/price needed for this row).
# ---------------------------------------------------------------------------
explore_mask = (f_all.index >= EXPLORE_START) & (f_all.index < EXPLORE_END)
f_explore = f_all[explore_mask]
z_explore = z[explore_mask]
print("\nexplore funding prints:", len(f_explore), " span:", f_explore.index.min(), "->", f_explore.index.max())
print("z coverage in explore:", z_explore.notna().sum(), "/", len(z_explore))

# ---------------------------------------------------------------------------
# 4. Threshold-crossing bars: |z| >= 1.5 in explore.
# ---------------------------------------------------------------------------
crossing_mask = z_explore.abs() >= Z_THRESHOLD
crossing_funding = f_explore[crossing_mask].dropna()
n_crossing = len(crossing_funding)
print(f"\nbars with |z| >= {Z_THRESHOLD} in explore: {n_crossing}")

if n_crossing == 0:
    raise SystemExit("No threshold-crossing bars found in explore - cannot compute the sanity check. "
                      "This itself would be reported as inconclusive.")

abs_funding = crossing_funding.abs()

# ---------------------------------------------------------------------------
# 5. Annualize, two ways.
# ---------------------------------------------------------------------------
ann_simple_pct = abs_funding * PRINTS_PER_YEAR * 100.0
ann_compound_pct = ((1.0 + abs_funding) ** PRINTS_PER_YEAR - 1.0) * 100.0

summary = pd.DataFrame({
    "raw_funding_abs": abs_funding,
    "ann_simple_pct": ann_simple_pct,
    "ann_compound_pct": ann_compound_pct,
})

print("\n=== C3.3 result: annualized |funding| at +/-1.5sigma-crossing bars, explore, BTC ===")
print(summary.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_string())

median_simple = float(ann_simple_pct.median())
median_compound = float(ann_compound_pct.median())
mean_simple = float(ann_simple_pct.mean())
p05_simple = float(ann_simple_pct.quantile(0.05))
p95_simple = float(ann_simple_pct.quantile(0.95))
min_simple = float(ann_simple_pct.min())
max_simple = float(ann_simple_pct.max())

print(f"\nmedian simple-annualized |funding| at threshold-crossing bars: {median_simple:.2f}%/yr")
print(f"mean simple-annualized: {mean_simple:.2f}%/yr, 5th/95th pct: {p05_simple:.2f}% / {p95_simple:.2f}%")
print(f"min/max simple-annualized: {min_simple:.2f}% / {max_simple:.2f}%")
print(f"median COMPOUNDED-annualized (cross-check): {median_compound:.2f}%/yr")
compound_vs_simple_ratio = median_compound / median_simple if median_simple != 0 else np.nan
print(f"compound/simple ratio at the median: {compound_vs_simple_ratio:.3f}x "
      f"(close to 1x means compounding does not change the order of magnitude)")

# ---------------------------------------------------------------------------
# 6. Verdict per pre-registered rule.
# ---------------------------------------------------------------------------
if n_crossing < MIN_CROSSING_BARS:
    verdict = "INCONCLUSIVE"
    reason = f"only {n_crossing} threshold-crossing bars in explore (< {MIN_CROSSING_BARS} minimum)"
elif LOW_BAR_PCT <= median_simple <= HIGH_BAR_PCT:
    verdict = "SUPPORTED"
    reason = f"median {median_simple:.2f}%/yr is within [{LOW_BAR_PCT}, {HIGH_BAR_PCT}]%/yr"
else:
    verdict = "REFUTED"
    which = "below 1%/yr (too small)" if median_simple < LOW_BAR_PCT else "above 10,000%/yr (units error)"
    reason = f"median {median_simple:.2f}%/yr is {which}"

print(f"\nVerdict per pre-registered rule: {verdict} ({reason})")

summary.to_csv(f"{RUN}\\cell_{CELL}_results.csv")

# ---------------------------------------------------------------------------
# 7. Plot.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
plot_vals = ann_simple_pct.replace(0, np.nan).dropna()
bins = np.logspace(np.log10(max(plot_vals.min(), 1e-3)), np.log10(plot_vals.max()), 40)
ax.hist(plot_vals, bins=bins, color="#1f77b4", alpha=0.85, edgecolor="white")
ax.set_xscale("log")
ax.axvline(LOW_BAR_PCT, color="gray", linestyle="--", linewidth=1.2, label=f"{LOW_BAR_PCT}%/yr (too small)")
ax.axvline(HIGH_BAR_PCT, color="red", linestyle="--", linewidth=1.2, label=f"{HIGH_BAR_PCT:,.0f}%/yr (units error)")
ax.axvline(median_simple, color="black", linewidth=1.6, label=f"median = {median_simple:.1f}%/yr")
ax.set_xlabel("Simple-annualized |funding| at |z|>=1.5 crossing bars (%/yr, log scale)")
ax.set_ylabel("count of 8h prints")
ax.legend(fontsize=8)
title_verdict = verdict.lower()
ax.set_title(f"C3.3 {title_verdict}: median annualized funding cost at +/-1.5sigma = {median_simple:.1f}%/yr "
             f"(n={n_crossing})", fontsize=10)
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_annualized_funding_at_threshold.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
