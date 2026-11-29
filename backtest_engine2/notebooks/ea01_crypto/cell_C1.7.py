"""cell_C1.7 -- EDA: C1's mechanism side bet (crowd-extreme x high-OI interaction), BTC, explore.

Sub-claim (SUBCLAIMS.md, C1.7): if "maximally tilted, no incremental buying power" is the real
mechanism behind C1's fade, the effect should be STRONGER when `sum_open_interest` is simultaneously
near a local high (leverage genuinely maxed) than when OI is flat/falling, at the same crowd-ratio
extreme.

Falsified if: interaction term (crowd-extreme x high-OI) t < 1.5, i.e. no incremental lift from also
being levered up.

See cell_C1.7_rule.md for the full pre-registered decision rule (written before this file).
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
CELL = "C1.7"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")

Z_LOOKBACK_BARS = 2016      # 7 days at 5-min bars, pre-registered by SUBCLAIMS.md's C1 PIT table
Z_MIN_PERIODS = 288         # 1 day warm-up floor (same as cell_C1.4)
OI_ROC_LOOKBACK = 288       # 24h, same construction as cell_C4.1 / cell_C7.1
HORIZON_BARS = 144          # 12h, same as cell_C1.4 (C1's own "the effect" row)
ENTRY_LAG = 1

# ---------------------------------------------------------------------------
# Load. Every load through the guard.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL,
             cols=["count_long_short_ratio", "sum_open_interest", "o", "h", "l", "c"],
             with_funding=False)

explore = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)].copy()
n_rows_explore = len(explore)

# ---------------------------------------------------------------------------
# Leg 1: crowd-extreme signed dummy D, same construction as cell_C1.4.
# ---------------------------------------------------------------------------
ratio = explore["count_long_short_ratio"].astype(float)
roll_mean = ratio.rolling(Z_LOOKBACK_BARS, min_periods=Z_MIN_PERIODS).mean()
roll_std = ratio.rolling(Z_LOOKBACK_BARS, min_periods=Z_MIN_PERIODS).std()
z = (ratio - roll_mean) / roll_std
z = z.replace([np.inf, -np.inf], np.nan)

q1_cut, q4_cut = z.quantile([0.20, 0.80])  # Q1 = bottom quintile, Q5 = top quintile boundary
D = pd.Series(0.0, index=explore.index)
D[z <= q1_cut] = 1.0    # Q1: crowd net-short extreme -> mechanism predicts +fwd return (long side)
D[z >= q4_cut] = -1.0   # Q5: crowd net-long extreme -> mechanism predicts -fwd return (short side)
D[z.isna()] = np.nan

# ---------------------------------------------------------------------------
# Leg 2: High-OI dummy H. Mask the known zero-artifact bars before any RoC.
# ---------------------------------------------------------------------------
oi_raw = explore["sum_open_interest"].astype(float)
oi_zero_mask = np.isclose(oi_raw, 0.0, atol=1e-9)
n_oi_zero_bars = int(oi_zero_mask.sum())
oi_clean = oi_raw.mask(oi_zero_mask)

roc = oi_clean / oi_clean.shift(OI_ROC_LOOKBACK) - 1.0
roc = roc.replace([np.inf, -np.inf], np.nan)

lo_cut, hi_cut = roc.quantile([1.0 / 3.0, 2.0 / 3.0])
H = pd.Series(np.nan, index=explore.index)
H[roc >= hi_cut] = 1.0   # top tercile: "near a local high" / building leverage
H[roc <= lo_cut] = 0.0   # bottom tercile: "flat/falling"
# middle tercile stays NaN -- excluded from the headline regression

# robustness-only: median split, all bars kept (no exclusion)
med_cut = roc.median()
H_med = (roc >= med_cut).astype(float)
H_med[roc.isna()] = np.nan

# ---------------------------------------------------------------------------
# Forward return, guard-enforced lag.
# ---------------------------------------------------------------------------
fwd = G.forward_return(explore, "bar_close", "bar_close", HORIZON_BARS, RUN, CELL, entry_lag=ENTRY_LAG)

panel = pd.DataFrame({"D": D, "H": H, "H_med": H_med, "fwd": fwd}, index=explore.index)

# ---------------------------------------------------------------------------
# Non-overlapping decision sample: step every 144 bars, same phase/anchor as cell_C1.4
# (first valid index after warm-up).
# ---------------------------------------------------------------------------
first_valid = panel.dropna(subset=["D", "fwd"]).index.min()
start_pos = panel.index.get_loc(first_valid)
non_overlap = panel.iloc[start_pos::HORIZON_BARS]

# Headline sample: drop NaNs in D, H, fwd (H's NaN includes the excluded middle tercile)
reg_df = non_overlap.dropna(subset=["D", "H", "fwd"]).copy()
reg_df["DH"] = reg_df["D"] * reg_df["H"]

n_reg = len(reg_df)
n_d_nonzero = int((reg_df["D"] != 0).sum())
n_dh_cells = reg_df.groupby(["D", "H"]).size()

# ---------------------------------------------------------------------------
# OLS via np.linalg.lstsq (the menu's own named tool), custom basis matrix [1, D, H, D*H].
# ---------------------------------------------------------------------------
def ols_lstsq(y: pd.Series, X_df: pd.DataFrame):
    X = np.column_stack([np.ones(len(X_df))] + [X_df[c].values for c in X_df.columns])
    yv = y.values.astype(float)
    beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    n, k = X.shape
    resid = yv - X @ beta
    dof = n - k
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    names = ["const"] + list(X_df.columns)
    out = pd.DataFrame({"coef": beta, "se": se, "t": t}, index=names)
    return out, n, dof

headline_table, n_headline, dof_headline = ols_lstsq(reg_df["fwd"], reg_df[["D", "H", "DH"]])

interaction_coef = headline_table.loc["DH", "coef"]
interaction_t = headline_table.loc["DH", "t"]

# ---------------------------------------------------------------------------
# Robustness: median-split H (no exclusion), same non-overlapping sample.
# ---------------------------------------------------------------------------
reg_df_med = non_overlap.dropna(subset=["D", "H_med", "fwd"]).copy()
reg_df_med["DH_med"] = reg_df_med["D"] * reg_df_med["H_med"]
robust_table, n_robust, dof_robust = ols_lstsq(
    reg_df_med["fwd"], reg_df_med[["D", "H_med", "DH_med"]]
)
robust_coef = robust_table.loc["DH_med", "coef"]
robust_t = robust_table.loc["DH_med", "t"]

# ---------------------------------------------------------------------------
# Descriptive cell means (extreme bars only, D != 0), for the plot and report.
# ---------------------------------------------------------------------------
extreme = reg_df[reg_df["D"] != 0].copy()
extreme["signed_fwd_bp"] = extreme["D"] * extreme["fwd"] * 1e4  # "fade payoff" in bp
cell_means = extreme.groupby("H")["signed_fwd_bp"].agg(["mean", "count"])

# ---------------------------------------------------------------------------
# Decision rule (copied from cell_C1.7_rule.md, written before this code)
# ---------------------------------------------------------------------------
min_cell_n = 30
cells_ok = True
for d_val in (-1.0, 1.0):
    for h_val in (0.0, 1.0):
        n_cell = int(((reg_df["D"] == d_val) & (reg_df["H"] == h_val)).sum())
        if n_cell < min_cell_n:
            cells_ok = False

if n_reg < 200 or not cells_ok:
    verdict = "INCONCLUSIVE"
    reason = (f"regression sample n={n_reg} (<200 floor) or a D/H cell has fewer than "
              f"{min_cell_n} observations -- interaction SE not trustworthy at this n.")
elif interaction_t >= 1.5 and interaction_coef > 0:
    verdict = "SUPPORTED"
    reason = (f"interaction coefficient is positive ({interaction_coef*1e4:.2f}bp-equiv) and "
              f"t={interaction_t:.2f} >= 1.5 -- high-OI adds incremental lift to the fade, "
              f"consistent with the 'maximally tilted, genuinely levered up' mechanism.")
elif interaction_t >= 1.5 and interaction_coef <= 0:
    verdict = "REFUTED"
    reason = (f"interaction t={interaction_t:.2f} clears 1.5 in magnitude but the coefficient is "
              f"negative ({interaction_coef*1e4:.2f}bp-equiv) -- high-OI is associated with a "
              f"WEAKER fade, not incremental lift; this is the wrong-sign refutation case the rule "
              f"pre-registered.")
else:
    verdict = "REFUTED"
    reason = f"interaction t={interaction_t:.2f} < 1.5 -- no incremental lift detected."

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print("=" * 78)
print(f"CELL {CELL} -- C1 mechanism side bet: crowd-extreme x high-OI interaction, BTC, explore "
      f"({EXPLORE_START.date()} -> {EXPLORE_END.date()})")
print("=" * 78)
print(f"explore rows (panel): {n_rows_explore:,}")
print(f"count_long_short_ratio z: q20={q1_cut:.4f} (Q1 cut), q80={q4_cut:.4f} (Q5 cut)")
print(f"sum_open_interest zero-artifact bars masked before RoC: {n_oi_zero_bars}")
print(f"24h OI RoC terciles: lo_cut={lo_cut:.6f}, hi_cut={hi_cut:.6f}, median={med_cut:.6f}")
print()
print(f"non-overlapping stepped sample (every {HORIZON_BARS} bars), first anchor: {first_valid}")
print(f"headline regression sample (D,H,fwd all present, middle OI tercile excluded): n={n_reg}")
print(f"  of which D!=0 (extreme quintile bars): {n_d_nonzero}")
print("cell sizes (D x H):")
print(n_dh_cells.to_string())
print()
print("HEADLINE OLS: fwd ~ const + D + H + D*H (non-overlapping, tercile-split H)")
print(headline_table.to_string())
print(f"dof={dof_headline}")
print()
print(f"HEADLINE interaction (D*H): coef={interaction_coef:.6f} ({interaction_coef*1e4:.2f}bp-equiv), "
      f"t={interaction_t:.3f}")
print()
print("ROBUSTNESS (context only): median-split H, no middle-tercile exclusion")
print(robust_table.to_string())
print(f"robust interaction (D*H_med): coef={robust_coef:.6f} ({robust_coef*1e4:.2f}bp-equiv), "
      f"t={robust_t:.3f}, n={n_robust}")
print()
print("Fade payoff (D * fwd_return, bp) on extreme bars only, split by High-OI (H):")
print(cell_means.assign(mean_bp=lambda d: d["mean"]).to_string())
print()
print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Save results CSVs (headline + robustness + cell means) for reviewer verification.
# ---------------------------------------------------------------------------
headline_out = headline_table.copy()
headline_out.to_csv("cell_C1.7_results.csv")

cell_means_out = cell_means.reset_index().rename(columns={"H": "high_oi", "mean": "mean_fade_bp",
                                                            "count": "n"})
cell_means_out.to_csv("cell_C1.7_cell_means.csv", index=False)

robust_table.to_csv("cell_C1.7_robustness_median_split.csv")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
bars = cell_means["mean"]
labels = ["Low-OI\n(flat/falling)" if h == 0 else "High-OI\n(near local high)" for h in bars.index]
colors = ["steelblue" if h == 0 else "darkorange" for h in bars.index]
ax.bar(labels, bars.values, color=colors)
for i, (h, row) in enumerate(cell_means.iterrows()):
    ax.text(i, row["mean"], f"{row['mean']:.1f}bp\nn={int(row['count'])}",
            ha="center", va="bottom" if row["mean"] >= 0 else "top", fontsize=9)
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_ylabel("mean fade payoff, 12h fwd (bp)")
ax.set_title("Fade payoff on crowd-extreme bars,\nby High- vs Low-OI state")

ax = axes[1]
ax.bar(["D", "H", "D*H\n(interaction)"], headline_table.loc[["D", "H", "DH"], "t"].values,
       color=["gray", "gray", "darkorange" if verdict == "SUPPORTED" else "crimson"])
ax.axhline(1.5, color="black", linewidth=1, linestyle="--", label="t=1.5 bar")
ax.axhline(-1.5, color="black", linewidth=1, linestyle="--")
ax.set_ylabel("OLS t-stat")
ax.set_title("Regression t-stats\n(fwd ~ const + D + H + D*H)")
ax.legend(fontsize=8)

fig.suptitle(
    f"C1.7: OI-buildup interaction is {verdict} -- D*H t={interaction_t:.2f} "
    f"(coef={interaction_coef*1e4:+.1f}bp-equiv, bar t>=1.5 & positive)",
    fontsize=11,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])

out_path = (r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots"
            r"\cell_C1.7_crowd_extreme_x_high_oi_interaction.png")
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")
