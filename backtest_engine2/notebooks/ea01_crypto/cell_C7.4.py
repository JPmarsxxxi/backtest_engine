"""cell_C7.4 -- EDA: C7 shape check.

Sub-claim (SUBCLAIMS.md, row C7.4): "Monotonic across deciles or top-decile-only."
Falsified if: Spearman rank correlation between RoC decile and forward vol <0.6.

Rule pre-registered in cell_C7.4_rule.md before this file was written.

Reuses cell_C7.1's audited constructions verbatim:
  - 12h causal RoC of sum_open_interest (144 bars @ 5-min)
  - 4h forward realized vol from bar_close 5-min log returns, entry_lag=1
      fwd_rv_t = sqrt( sum_{k=1..48} r_{t+entry_lag+k}^2 )
Does NOT re-audit these (C7.1 already did, independently, 0/500 mismatches). Adds its own
zero-OI-episode handling (nulled at source, before any RoC is computed) and its own
expanding-quantile decile cut.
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

RUN = "notebooks/ea01_crypto"
CELL = "C7.4"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 inclusive

ROC_LOOKBACK_BARS = 144   # 12h @ 5-min -- pre-registered C7 headline
VOL_HORIZON_BARS = 48     # 4h @ 5-min -- pre-registered C7 headline
ENTRY_LAG = 1
MIN_PERIODS_Q = 8640      # ~30 days of 5-min bars, expanding-quantile warm-up
N_DECILES = 10
MIN_BUCKET_N = 1000
SPEARMAN_BAR = 0.6

# zero-OI glitch episodes, BTC, explore (DATA_CARD.md, confirmed by cell_C4.1 and cell_C7.1)
ZERO_OI_EPISODES = [
    ("2021-05-22 04:25", "2021-05-22 05:10"),
    ("2022-03-07 15:30", "2022-03-08 01:05"),
    ("2022-03-08 07:10", "2022-03-08 07:10"),
]

# ---------------------------------------------------------------------------
# Load. Every load through the guard.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_open_interest", "o", "h", "l", "c"], with_funding=False)
explore = df[(df.index >= EXPLORE_START) & (df.index <= EXPLORE_END)].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())

# ---------------------------------------------------------------------------
# 1. Null sum_open_interest on the known zero-OI glitch bars, BEFORE any RoC.
# ---------------------------------------------------------------------------
oi = explore["sum_open_interest"].astype(float)
n_zero_before = int((oi == 0.0).sum())

zero_mask = pd.Series(False, index=explore.index)
for start, end in ZERO_OI_EPISODES:
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC")
    zero_mask |= (explore.index >= s) & (explore.index <= e)

n_nulled = int(zero_mask.sum())
oi_clean = oi.copy()
oi_clean[zero_mask] = np.nan
n_zero_after = int((oi_clean == 0.0).sum())
print(f"zero-OI bars found (raw ==0.0): {n_zero_before}  |  bars nulled by named episodes: {n_nulled}  "
      f"|  exact-zero bars remaining after nulling: {n_zero_after}")

# ---------------------------------------------------------------------------
# 2. 12h causal RoC (identical formula to cell_C7.1), on the cleaned OI series.
# ---------------------------------------------------------------------------
roc = oi_clean / oi_clean.shift(ROC_LOOKBACK_BARS) - 1.0
roc = roc.replace([np.inf, -np.inf], np.nan)
roc.name = "oi_roc_12h"
n_finite_roc = int(roc.notna().sum())
n_extreme = int((roc.abs() > 0.5).sum())
print(f"12h RoC: n finite = {n_finite_roc:,}  |  |RoC|>0.5 remaining after nulling: {n_extreme}  "
      f"(cell_C7.1 found 133 before any nulling)")

# ---------------------------------------------------------------------------
# 3. Point-in-time decile labels via expanding quantile thresholds on the RoC
#    series itself (already 5-min resolution -- no separate print series to
#    cut on, unlike funding).
# ---------------------------------------------------------------------------
quantile_levels = [i / N_DECILES for i in range(1, N_DECILES)]  # 0.1..0.9
thresholds = pd.DataFrame({q: roc.expanding(min_periods=MIN_PERIODS_Q).quantile(q) for q in quantile_levels})

thr_vals = thresholds.values
roc_vals = roc.values
decile_vals = np.full(len(roc), np.nan)
valid = roc.notna().values & thresholds.notna().all(axis=1).values
decile_vals[valid] = (roc_vals[valid, None] > thr_vals[valid]).sum(axis=1)
decile = pd.Series(decile_vals, index=roc.index, name="oi_roc_decile")
print("decile labels: n valid =", int(decile.notna().sum()),
      " distinct labels =", sorted(decile.dropna().unique()))

# ---------------------------------------------------------------------------
# 4. Forward 4h realized vol (identical formula to cell_C7.1).
# ---------------------------------------------------------------------------
logc = np.log(explore["bar_close"].astype(float))
ret5 = logc.diff()
sq = ret5 ** 2
S = sq.rolling(VOL_HORIZON_BARS).sum()
fwd_rv = np.sqrt(S.shift(-(ENTRY_LAG + VOL_HORIZON_BARS)))
fwd_rv.name = "fwd_rv_4h"

# ---------------------------------------------------------------------------
# 5. Join, drop non-finite, build decile bucket table.
# ---------------------------------------------------------------------------
both = pd.concat([decile, fwd_rv], axis=1).dropna()
both.columns = ["decile", "fwd_rv"]
n_total = len(both)
print(f"\njoined (decile, fwd_rv) finite pairs: {n_total:,}")

bucket_counts = both.groupby("decile").size()
bucket_means = both.groupby("decile")["fwd_rv"].mean()
bucket_medians = both.groupby("decile")["fwd_rv"].median()
n_buckets_present = bucket_counts.shape[0]
min_bucket_n = int(bucket_counts.min()) if n_buckets_present else 0

bucket_table = pd.DataFrame({"n": bucket_counts, "mean_fwd_rv": bucket_means, "median_fwd_rv": bucket_medians})
print("\n=== decile bucket table (12h RoC -> 4h fwd realized vol, BTC, explore) ===")
print(bucket_table.to_string())

buckets_trustworthy = (n_buckets_present == N_DECILES) and (min_bucket_n >= MIN_BUCKET_N)

# ---------------------------------------------------------------------------
# 6. Headline statistic: Spearman rank correlation, decile index vs bucket mean.
# ---------------------------------------------------------------------------
if buckets_trustworthy:
    dec_index = bucket_table.index.values.astype(float)
    dec_means = bucket_table["mean_fwd_rv"].values
    rho_decile, p_decile = spearmanr(dec_index, dec_means)
else:
    rho_decile, p_decile = float("nan"), float("nan")

# --- robustness: quintile resolution (5 buckets) ---
N_QUINTILES = 5
q_levels = [i / N_QUINTILES for i in range(1, N_QUINTILES)]
q_thresholds = pd.DataFrame({q: roc.expanding(min_periods=MIN_PERIODS_Q).quantile(q) for q in q_levels})
q_thr_vals = q_thresholds.values
q_valid = roc.notna().values & q_thresholds.notna().all(axis=1).values
quintile_vals = np.full(len(roc), np.nan)
quintile_vals[q_valid] = (roc_vals[q_valid, None] > q_thr_vals[q_valid]).sum(axis=1)
quintile = pd.Series(quintile_vals, index=roc.index, name="oi_roc_quintile")

both_q = pd.concat([quintile, fwd_rv], axis=1).dropna()
both_q.columns = ["quintile", "fwd_rv"]
q_bucket_means = both_q.groupby("quintile")["fwd_rv"].mean()
q_bucket_counts = both_q.groupby("quintile").size()
q_trustworthy = (q_bucket_counts.shape[0] == N_QUINTILES) and (q_bucket_counts.min() >= MIN_BUCKET_N)
if q_trustworthy:
    rho_quintile, p_quintile = spearmanr(q_bucket_means.index.values.astype(float), q_bucket_means.values)
else:
    rho_quintile, p_quintile = float("nan"), float("nan")

# --- context only: full bar-level Spearman IC, raw RoC vs fwd_rv (not decision-driving) ---
raw_both = pd.concat([roc, fwd_rv], axis=1).dropna()
raw_both.columns = ["roc", "fwd_rv"]
rho_raw, p_raw = spearmanr(raw_both["roc"], raw_both["fwd_rv"])

print(f"\nbuckets present: {n_buckets_present}/{N_DECILES}  min_bucket_n={min_bucket_n}  "
      f"trustworthy={buckets_trustworthy}")
print(f"HEADLINE: Spearman(decile_index, mean_fwd_rv), n=10 points -> rho={rho_decile:.4f}  p={p_decile:.4g}")
print(f"robustness: Spearman(quintile_index, mean_fwd_rv), n=5 points -> rho={rho_quintile:.4f}  p={p_quintile:.4g}"
      f"  (trustworthy={q_trustworthy})")
print(f"context only (not decision-driving): bar-level Spearman IC(raw RoC, fwd_rv), n={len(raw_both):,} "
      f"-> rho={rho_raw:.4f}  p={p_raw:.4g}")

# ---------------------------------------------------------------------------
# 7. Verdict.
# ---------------------------------------------------------------------------
if not buckets_trustworthy:
    verdict = "INCONCLUSIVE"
    reason = (f"decile buckets not trustworthy: {n_buckets_present}/{N_DECILES} populated, "
              f"min_bucket_n={min_bucket_n} (floor {MIN_BUCKET_N}).")
elif rho_decile >= SPEARMAN_BAR:
    verdict = "SUPPORTED"
    reason = f"rho={rho_decile:.4f} >= {SPEARMAN_BAR} bar -- forward vol rises monotonically across deciles."
else:
    verdict = "REFUTED"
    reason = f"rho={rho_decile:.4f} < {SPEARMAN_BAR} bar -- pattern is not monotone across deciles."

print(f"\nVERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Save results.
# ---------------------------------------------------------------------------
results = pd.DataFrame([{
    "n_total": n_total, "n_buckets_present": n_buckets_present, "min_bucket_n": min_bucket_n,
    "buckets_trustworthy": buckets_trustworthy,
    "rho_decile_headline": rho_decile, "p_decile_headline": p_decile,
    "rho_quintile_robustness": rho_quintile, "p_quintile_robustness": p_quintile,
    "rho_raw_barlevel_context": rho_raw, "p_raw_barlevel_context": p_raw,
    "spearman_bar": SPEARMAN_BAR, "verdict": verdict,
}])
results.to_csv(rf"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_{CELL}_results.csv", index=False)
bucket_table.to_csv(rf"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_{CELL}_decile_buckets.csv")

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
bt = bucket_table.sort_index()
colors = ["#d62728" if d == N_DECILES - 1 else "#1f77b4" for d in bt.index]
ax.bar(bt.index.astype(int), bt["mean_fwd_rv"], color=colors)
for d, row in bt.iterrows():
    ax.text(int(d), row["mean_fwd_rv"], f"n={int(row['n']):,}", ha="center", va="bottom", fontsize=7, rotation=90)
ax.set_xlabel("12h OI RoC decile (0=most negative/smallest .. 9=largest buildup)")
ax.set_ylabel("mean forward 4h realized vol")
verdict_lower = verdict.lower()
ax.set_title(f"C7.4 {verdict_lower}: decile-vs-fwd-vol Spearman rho={rho_decile:.2f} vs {SPEARMAN_BAR} bar (BTC, explore)",
             fontsize=10)
plt.tight_layout()
plot_path = rf"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_{CELL}_decile_vs_fwd_vol.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
