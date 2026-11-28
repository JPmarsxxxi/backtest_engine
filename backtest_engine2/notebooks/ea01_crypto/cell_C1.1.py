"""
cell_C1.1 — EDA: C1 existence check.

Sub-claim (SUBCLAIMS.md, row C1.1):
Raw Spearman IC between `count_long_short_ratio` z (7d) and forward return exists
on explore, BTC, at the three horizons already logged (alpha_log.md:81: 6h/12h/24h).

Falsified if |IC| < 0.03 at all of 6h/12h/24h on explore, OR sign disagrees with
alpha_log.md:81's TRAIN sign (negative) at all three.

Rule pre-registered in cell_C1.1_rule.md before this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C1.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")   # BTC discovery start, informational only
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

Z_WINDOW_BARS = 2016     # 7 days at 5-minute bars, pre-registered lookback (SUBCLAIMS.md C1 PIT rule)
Z_MIN_PERIODS = 288      # 1 day warm-up floor before first z is emitted (matches cell_C1.4)
HORIZONS_H = {"6h": 72, "12h": 144, "24h": 288}   # 5-min bars per horizon, matching alpha_log.md:81
IC_THRESHOLD = 0.03
TRAIN_SIGN = -1   # alpha_log.md:81: 6h -0.0727, 12h -0.0874, 24h -0.0573 -- all negative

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
# 4. Forward returns at 6h/12h/24h, entry_lag=1 bar (guard-enforced minimum).
# ---------------------------------------------------------------------------
results = []
for label, hz in HORIZONS_H.items():
    fwd = G.forward_return(explore, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    both = pd.concat([explore["ratio_z_7d"], fwd], axis=1).dropna()
    n = len(both)
    if n > 2:
        ic, p = spearmanr(both["ratio_z_7d"], both.iloc[:, 1])
    else:
        ic, p = np.nan, np.nan
    # informational-only naive t using raw n (overlapping bars inflate this; not the decision rule)
    t_naive = ic * np.sqrt(max(n - 2, 0)) / np.sqrt(max(1 - ic ** 2, 1e-12)) if n > 2 else np.nan
    sign_matches_train = bool(np.sign(ic) == TRAIN_SIGN) if not np.isnan(ic) else False
    results.append({"horizon": label, "bars": hz, "n": n, "spearman_IC": ic,
                     "p_value": p, "t_naive_overlapping": t_naive,
                     "abs_IC": abs(ic), "clears_0.03": abs(ic) >= IC_THRESHOLD,
                     "sign_matches_TRAIN_negative": sign_matches_train})

res_df = pd.DataFrame(results)
print("\n=== C1.1 result table (explore, BTC) ===")
print(res_df.to_string(index=False))

any_clears_with_sign = bool((res_df["clears_0.03"] & res_df["sign_matches_TRAIN_negative"]).any())
all_below_thresh = bool((~res_df["clears_0.03"]).all())
all_sign_disagree = bool((~res_df["sign_matches_TRAIN_negative"]).all())

if all_below_thresh or all_sign_disagree:
    verdict = "REFUTED"
elif any_clears_with_sign:
    verdict = "SUPPORTED"
else:
    verdict = "REFUTED"  # falls between: some clear threshold but wrong sign, none both -- per rule this is not "supported"

print(f"\nVerdict per pre-registered rule: {verdict} "
      f"(supported if |IC|>=0.03 AND sign matches TRAIN-negative at >=1 horizon; "
      f"refuted if |IC|<0.03 at all three OR sign disagrees at all three)")
print(f"  all_below_0.03_threshold: {all_below_thresh}")
print(f"  all_sign_disagree_with_TRAIN: {all_sign_disagree}")

res_df.to_csv(f"{RUN}\\cell_{CELL}_results.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Plot.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.5))
colors = []
for clears, sign_ok in zip(res_df["clears_0.03"], res_df["sign_matches_TRAIN_negative"]):
    if clears and sign_ok:
        colors.append("#1f77b4")   # supported leg
    else:
        colors.append("#d62728")   # fails the row's bar
bars = ax.bar(res_df["horizon"], res_df["spearman_IC"], color=colors)
ax.axhline(IC_THRESHOLD, color="gray", linestyle="--", linewidth=1, label="+0.03 threshold")
ax.axhline(-IC_THRESHOLD, color="gray", linestyle="--", linewidth=1, label="-0.03 threshold")
ax.axhline(0, color="black", linewidth=0.8)
for b, ic, n in zip(bars, res_df["spearman_IC"], res_df["n"]):
    ax.text(b.get_x() + b.get_width() / 2, ic + (0.001 if ic >= 0 else -0.003),
            f"{ic:.4f}\nn={n:,}", ha="center", va="bottom" if ic >= 0 else "top", fontsize=8)
max_abs_ic = res_df["abs_IC"].max()
title_verdict = verdict.lower()
ax.set_title(f"C1.1 {title_verdict}: max |IC| = {max_abs_ic:.4f} vs 0.03 bar "
             f"(count_long_short_ratio 7d-z vs fwd BTC return, explore)", fontsize=10)
ax.set_ylabel("Spearman IC (7d-z ratio vs forward return)")
ax.legend(fontsize=8)
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_ic_by_horizon.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
