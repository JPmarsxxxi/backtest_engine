"""
cell_C1.4 — EDA: C1 "the effect" (portfolio-sort magnitude test).

Sub-claim (SUBCLAIMS.md, row C1.4):
7d-z quintile portfolio (top vs bottom quintile, fade direction) forward return,
12h horizon, explore only.

Falsified if mean spread <5bp OR t<2 on explore.

Rule pre-registered in cell_C1.4_rule.md before this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C1.4"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")   # BTC discovery start, informational only
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

Z_WINDOW_BARS = 2016      # 7 days at 5-minute bars, pre-registered lookback (SUBCLAIMS.md C1 PIT rule)
Z_MIN_PERIODS = 288       # 1 day warm-up floor before first z is emitted
HORIZON_BARS = 144        # 12h at 5-minute bars
SPREAD_THRESHOLD_BP = 5.0
T_THRESHOLD = 2.0
MIN_NONOVERLAP_N = 200

# ---------------------------------------------------------------------------
# 1. Load BTC panel: raw ratio + price, discovery-clipped by the guard already.
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
                 with_funding=False)
print("panel span:", panel.index.min(), "->", panel.index.max(), "rows:", len(panel))
print("count_long_short_ratio coverage (full discovery): %.2f%%" %
      (panel["count_long_short_ratio"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 2. 7-day trailing causal z-score of the raw ratio (inclusive of bar t).
# ---------------------------------------------------------------------------
r = panel["count_long_short_ratio"].astype(float)
roll_mean = r.rolling(Z_WINDOW_BARS, min_periods=Z_MIN_PERIODS).mean()
roll_std = r.rolling(Z_WINDOW_BARS, min_periods=Z_MIN_PERIODS).std(ddof=0)
z = (r - roll_mean) / roll_std
z = z.replace([np.inf, -np.inf], np.nan)
z.name = "ratio_z_7d"
print("z_7d: first valid", z.first_valid_index(), " n valid:", z.notna().sum(), "/", len(z))

panel = panel.assign(ratio_z_7d=z)

# ---------------------------------------------------------------------------
# 3. Slice to EXPLORE only.
# ---------------------------------------------------------------------------
explore = panel[panel.index < EXPLORE_END].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())
print("ratio_z_7d coverage in explore: %.2f%%" % (explore["ratio_z_7d"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 4. Forward return at 12h, entry_lag=1 bar (guard-enforced minimum).
# ---------------------------------------------------------------------------
fwd = G.forward_return(explore, "bar_close", "bar_close", HORIZON_BARS, RUN, CELL, entry_lag=1)
explore = explore.assign(fwd_12h=fwd)

both = explore[["ratio_z_7d", "fwd_12h"]].dropna().copy()
print("usable (z & fwd both present) rows in explore:", len(both))

# ---------------------------------------------------------------------------
# 5. Quintile cut: static, from the full explore-window distribution of z (design
#    choice recorded in cell_C1.4_rule.md — a portfolio-sort construction, not a
#    live expanding threshold).
# ---------------------------------------------------------------------------
both["quintile"] = pd.qcut(both["ratio_z_7d"], 5, labels=[1, 2, 3, 4, 5])
q_counts = both["quintile"].value_counts().sort_index()
print("\nquintile counts (full overlapping explore sample):")
print(q_counts.to_string())

# ---------------------------------------------------------------------------
# 6a. Overlapping, full-sample descriptive numbers (context only, not the decision stat).
# ---------------------------------------------------------------------------
q1_all = both.loc[both["quintile"] == 1, "fwd_12h"]
q5_all = both.loc[both["quintile"] == 5, "fwd_12h"]
spread_overlap_bp = (q1_all.mean() - q5_all.mean()) * 10000
t_overlap, p_overlap = ttest_ind(q1_all, q5_all, equal_var=False)
print(f"\n[context, overlapping, informational only] Q1-Q5 spread = {spread_overlap_bp:.2f} bp, "
      f"naive t = {t_overlap:.2f} (n_Q1={len(q1_all)}, n_Q5={len(q5_all)}) "
      f"-- inflated by 12h-window overlap, NOT the decision statistic")

# ---------------------------------------------------------------------------
# 6b. Non-overlapping decision sample: one observation per 12h window (every 144
#     bars), starting at the first valid index in `both`. This is the pre-registered
#     decision statistic (cell_C1.4_rule.md).
# ---------------------------------------------------------------------------
both_sorted = both.sort_index()
positions = np.arange(len(both_sorted))
nonoverlap_mask = (positions % HORIZON_BARS) == 0
nonoverlap = both_sorted.iloc[nonoverlap_mask]
print(f"\nnon-overlapping decision sample: {len(nonoverlap)} observations "
      f"(one per {HORIZON_BARS} bars / 12h)")

q1_no = nonoverlap.loc[nonoverlap["quintile"] == 1, "fwd_12h"]
q5_no = nonoverlap.loc[nonoverlap["quintile"] == 5, "fwd_12h"]
n_q1_no, n_q5_no = len(q1_no), len(q5_no)
spread_bp = (q1_no.mean() - q5_no.mean()) * 10000
t_stat, p_val = ttest_ind(q1_no, q5_no, equal_var=False)

print(f"\n=== C1.4 decision statistic (non-overlapping, explore, BTC) ===")
print(f"Q1 (low z, fade-long)  n={n_q1_no}  mean fwd_12h={q1_no.mean()*10000:.2f}bp")
print(f"Q5 (high z, fade-short) n={n_q5_no}  mean fwd_12h={q5_no.mean()*10000:.2f}bp")
print(f"fade spread (Q1 - Q5) = {spread_bp:.2f} bp")
print(f"Welch t-stat = {t_stat:.2f}, p = {p_val:.4g}")

# ---------------------------------------------------------------------------
# 7. Verdict against the pre-registered rule.
# ---------------------------------------------------------------------------
n_total_nonoverlap = n_q1_no + n_q5_no
if n_total_nonoverlap < MIN_NONOVERLAP_N:
    verdict = "INCONCLUSIVE"
    reason = f"non-overlapping Q1+Q5 n={n_total_nonoverlap} < {MIN_NONOVERLAP_N} floor"
elif spread_bp >= SPREAD_THRESHOLD_BP and t_stat >= T_THRESHOLD:
    verdict = "SUPPORTED"
    reason = f"spread={spread_bp:.2f}bp >= {SPREAD_THRESHOLD_BP}bp AND t={t_stat:.2f} >= {T_THRESHOLD}"
else:
    verdict = "REFUTED"
    reason = f"spread={spread_bp:.2f}bp (need >= {SPREAD_THRESHOLD_BP}bp) OR t={t_stat:.2f} (need >= {T_THRESHOLD})"

print(f"\nVerdict per pre-registered rule: {verdict} ({reason})")

res_df = pd.DataFrame([{
    "n_nonoverlap_total": n_total_nonoverlap, "n_Q1": n_q1_no, "n_Q5": n_q5_no,
    "spread_bp_nonoverlap": spread_bp, "t_stat_nonoverlap": t_stat, "p_val_nonoverlap": p_val,
    "spread_bp_overlap_context": spread_overlap_bp, "t_naive_overlap_context": t_overlap,
    "verdict": verdict,
}])
res_df.to_csv(f"{RUN}\\cell_{CELL}_results.csv", index=False)

# ---------------------------------------------------------------------------
# 8. Plot: quintile mean forward return (non-overlapping sample), all 5 buckets,
#    fade spread and verdict number in the title.
# ---------------------------------------------------------------------------
q_means_bp = nonoverlap.groupby("quintile", observed=True)["fwd_12h"].mean() * 10000
q_ns = nonoverlap.groupby("quintile", observed=True)["fwd_12h"].count()

fig, ax = plt.subplots(figsize=(8.5, 6))
colors = ["#1f77b4"] * 5
colors[0] = "#2ca02c"   # Q1 = fade-long leg
colors[4] = "#d62728"   # Q5 = fade-short leg
bars = ax.bar([str(i) for i in q_means_bp.index], q_means_bp.values, color=colors)
ax.axhline(0, color="black", linewidth=0.8)
for b, v, n in zip(bars, q_means_bp.values, q_ns.values):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.5 if v >= 0 else -0.5),
            f"{v:.2f}bp\nn={n}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
title_verdict = verdict.lower()
ax.set_title(f"C1.4 {title_verdict}: fade spread (Q1-Q5) = {spread_bp:.2f}bp, t={t_stat:.2f} (need >=5bp, t>=2)\n"
             f"7d-z quintiles, 12h fwd return, BTC explore, non-overlapping sample",
             fontsize=10)
ax.set_xlabel("7d-z quintile of count_long_short_ratio (1=lowest/most net-short, 5=highest/most net-long)")
ax.set_ylabel("mean forward 12h return (bp)")
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_quintile_spread.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
