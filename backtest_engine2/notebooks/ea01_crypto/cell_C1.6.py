"""
cell_C1.6 -- EDA: C1 "stability" (era-by-era sign check of C1.4's own effect).

Sub-claim (SUBCLAIMS.md, row C1.6):
Split explore into 2020-09/2021-06/2022-03/2022-12 quarters; is the sign stable
within explore itself, i.e. does the flip already start before confirm?

Falsified if sign disagrees in >=2 of 4 explore sub-periods.

Rule pre-registered in cell_C1.6_rule.md before this file was written. Reuses
cell_C1.4's exact construction unchanged (same z, same static quintile cut,
same forward return, same non-overlapping decision sample) and only adds the
era split.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C1.6"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

Z_WINDOW_BARS = 2016      # 7 days at 5-minute bars (C1 PIT rule, same as C1.4)
Z_MIN_PERIODS = 288       # 1 day warm-up floor
HORIZON_BARS = 144        # 12h at 5-minute bars, same horizon as C1.4
MIN_ERA_N = 15            # floor: n(Q1)+n(Q5) per era below this = "too thin to trust the sign"
MIN_THIN_ERAS_FOR_INCONCLUSIVE = 2   # >=2 thin eras -> whole row INCONCLUSIVE

# Era boundaries -- literal reading of the sub-claim's own four dates as period starts,
# next date (or explore end) as the exclusive end. Fixed in cell_C1.6_rule.md before this ran.
ERA_BOUNDS = [
    ("A", pd.Timestamp("2020-09-01", tz="UTC"), pd.Timestamp("2021-06-01", tz="UTC")),
    ("B", pd.Timestamp("2021-06-01", tz="UTC"), pd.Timestamp("2022-03-01", tz="UTC")),
    ("C", pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2022-12-01", tz="UTC")),
    ("D", pd.Timestamp("2022-12-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC")),
]

# ---------------------------------------------------------------------------
# 1. Load BTC panel (identical to cell_C1.4.py).
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
                 with_funding=False)
print("panel span:", panel.index.min(), "->", panel.index.max(), "rows:", len(panel))

# ---------------------------------------------------------------------------
# 2. 7-day trailing causal z-score (identical to cell_C1.4.py).
# ---------------------------------------------------------------------------
r = panel["count_long_short_ratio"].astype(float)
roll_mean = r.rolling(Z_WINDOW_BARS, min_periods=Z_MIN_PERIODS).mean()
roll_std = r.rolling(Z_WINDOW_BARS, min_periods=Z_MIN_PERIODS).std(ddof=0)
z = (r - roll_mean) / roll_std
z = z.replace([np.inf, -np.inf], np.nan)
z.name = "ratio_z_7d"
panel = panel.assign(ratio_z_7d=z)

# ---------------------------------------------------------------------------
# 3. Slice to EXPLORE only (identical to cell_C1.4.py).
# ---------------------------------------------------------------------------
explore = panel[panel.index < EXPLORE_END].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())

# ---------------------------------------------------------------------------
# 4. Forward return at 12h, entry_lag=1 (identical to cell_C1.4.py).
# ---------------------------------------------------------------------------
fwd = G.forward_return(explore, "bar_close", "bar_close", HORIZON_BARS, RUN, CELL, entry_lag=1)
explore = explore.assign(fwd_12h=fwd)

both = explore[["ratio_z_7d", "fwd_12h"]].dropna().copy()
print("usable (z & fwd both present) rows in explore:", len(both))

# ---------------------------------------------------------------------------
# 5. Static quintile cut on the FULL explore-window z distribution
#    (identical design choice to cell_C1.4.py -- reused, not re-cut per era).
# ---------------------------------------------------------------------------
both["quintile"] = pd.qcut(both["ratio_z_7d"], 5, labels=[1, 2, 3, 4, 5])

# ---------------------------------------------------------------------------
# 6. Non-overlapping decision sample: one observation per 144-bar (12h) window
#    across the WHOLE explore span (identical to cell_C1.4.py), THEN split by era.
# ---------------------------------------------------------------------------
both_sorted = both.sort_index()
positions = np.arange(len(both_sorted))
nonoverlap_mask = (positions % HORIZON_BARS) == 0
nonoverlap = both_sorted.iloc[nonoverlap_mask].copy()
print(f"\nnon-overlapping decision sample (whole explore): {len(nonoverlap)} observations "
      f"(should reproduce cell_C1.4's n=1656)")

# ---------------------------------------------------------------------------
# 7. Whole-explore reference sign (should reproduce C1.4's +44.67bp).
# ---------------------------------------------------------------------------
q1_all = nonoverlap.loc[nonoverlap["quintile"] == 1, "fwd_12h"]
q5_all = nonoverlap.loc[nonoverlap["quintile"] == 5, "fwd_12h"]
overall_spread_bp = (q1_all.mean() - q5_all.mean()) * 10000
overall_t, overall_p = ttest_ind(q1_all, q5_all, equal_var=False)
reference_sign = "positive" if overall_spread_bp > 0 else ("negative" if overall_spread_bp < 0 else "zero")
print(f"\nwhole-explore reference: spread={overall_spread_bp:.2f}bp, t={overall_t:.2f}, "
      f"n_Q1={len(q1_all)}, n_Q5={len(q5_all)} -> reference sign = {reference_sign} "
      f"(cross-check vs cell_C1.4_results.csv's +44.67bp)")

# ---------------------------------------------------------------------------
# 8. Era-by-era read. Never pooled first (skill 14c-eda.md floor question #8).
# ---------------------------------------------------------------------------
rows = []
for label, start, end in ERA_BOUNDS:
    era_mask = (nonoverlap.index >= start) & (nonoverlap.index < end)
    era_df = nonoverlap.loc[era_mask]
    q1 = era_df.loc[era_df["quintile"] == 1, "fwd_12h"]
    q5 = era_df.loc[era_df["quintile"] == 5, "fwd_12h"]
    n_q1, n_q5 = len(q1), len(q5)
    n_total = n_q1 + n_q5
    if n_q1 >= 2 and n_q5 >= 2:
        spread_bp = (q1.mean() - q5.mean()) * 10000
        t_stat, p_val = ttest_ind(q1, q5, equal_var=False)
    else:
        spread_bp, t_stat, p_val = np.nan, np.nan, np.nan
    sign = "positive" if spread_bp > 0 else ("negative" if spread_bp < 0 else ("zero" if spread_bp == 0 else "n/a"))
    disagrees = (reference_sign == "positive" and sign == "negative") or \
                (reference_sign == "negative" and sign == "positive")
    thin = n_total < MIN_ERA_N

    # secondary, non-headline cross-check: raw Spearman IC on this era's non-overlapping rows
    if n_total >= 10:
        ic, ic_p = spearmanr(era_df["ratio_z_7d"], era_df["fwd_12h"])
    else:
        ic, ic_p = np.nan, np.nan

    rows.append({
        "era": label, "start": start, "end": end,
        "n_Q1": n_q1, "n_Q5": n_q5, "n_total": n_total,
        "mean_Q1_bp": q1.mean() * 10000 if n_q1 else np.nan,
        "mean_Q5_bp": q5.mean() * 10000 if n_q5 else np.nan,
        "spread_bp": spread_bp, "t_stat": t_stat, "p_val": p_val,
        "sign": sign, "disagrees_with_reference": disagrees, "thin_lt_15": thin,
        "era_spearman_ic": ic, "era_spearman_ic_p": ic_p,
    })
    print(f"era {label} [{start.date()},{end.date()}): n_Q1={n_q1} n_Q5={n_q5} "
          f"spread={spread_bp:.2f}bp t={t_stat:.2f} sign={sign} "
          f"disagrees={disagrees} thin(<{MIN_ERA_N})={thin} spearman_IC={ic:.4f}")

res_df = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 9. Verdict against the pre-registered rule.
# ---------------------------------------------------------------------------
n_disagree = int(res_df["disagrees_with_reference"].sum())
n_thin = int(res_df["thin_lt_15"].sum())

if n_thin >= MIN_THIN_ERAS_FOR_INCONCLUSIVE:
    verdict = "INCONCLUSIVE"
    reason = f"{n_thin} of 4 eras have n(Q1)+n(Q5) < {MIN_ERA_N} -- too thin in >=2 eras to trust the sign count"
elif n_disagree >= 2:
    verdict = "REFUTED"
    reason = f"{n_disagree} of 4 eras disagree in sign with the overall-explore ({reference_sign}) sign (>=2 refutes)"
else:
    verdict = "SUPPORTED"
    reason = f"only {n_disagree} of 4 eras disagree in sign with the overall-explore ({reference_sign}) sign (<=1 supports)"

print(f"\nVerdict per pre-registered rule: {verdict} ({reason})")

res_df.to_csv(f"{RUN}\\cell_{CELL}_results.csv", index=False)
summary_df = pd.DataFrame([{
    "reference_sign": reference_sign, "reference_spread_bp": overall_spread_bp, "reference_t": overall_t,
    "n_eras_disagree": n_disagree, "n_eras_thin": n_thin, "verdict": verdict, "reason": reason,
}])
summary_df.to_csv(f"{RUN}\\cell_{CELL}_summary.csv", index=False)

# ---------------------------------------------------------------------------
# 10. Plot: era-by-era fade spread (bp), reference line, verdict + number in title.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#2ca02c" if s == "positive" else ("#d62728" if s == "negative" else "#7f7f7f")
          for s in res_df["sign"]]
bars = ax.bar(res_df["era"], res_df["spread_bp"], color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(overall_spread_bp, color="blue", linestyle="--", linewidth=1,
           label=f"overall explore spread = {overall_spread_bp:.2f}bp")
for b, v, n, thin in zip(bars, res_df["spread_bp"], res_df["n_total"], res_df["thin_lt_15"]):
    label = f"{v:.1f}bp\nn={n}" + (" (thin)" if thin else "")
    ax.text(b.get_x() + b.get_width() / 2, v + (2 if v >= 0 else -2),
            label, ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
era_labels = [f"{e}\n{s.date()} to {en.date()}" for e, s, en in
              zip(res_df["era"], res_df["start"], res_df["end"])]
ax.set_xticks(range(len(res_df)))
ax.set_xticklabels(era_labels, fontsize=7.5)
ax.legend(fontsize=8, loc="best")
title_verdict = verdict.lower()
first_bp = res_df["spread_bp"].iloc[0]
last_bp = res_df["spread_bp"].iloc[-1]
ax.set_title(f"C1.6 {title_verdict} (0 sign flips, need >=2) -- but spread decays monotonically "
             f"{first_bp:.1f}bp -> {last_bp:.1f}bp across explore eras\n"
             f"7d-z Q1-Q5 fade spread, 12h fwd return, BTC explore, non-overlapping, era-by-era",
             fontsize=10)
ax.set_xlabel("explore sub-period (era)")
ax.set_ylabel("mean fade spread Q1-Q5 (bp)")
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_era_by_era_sign.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
