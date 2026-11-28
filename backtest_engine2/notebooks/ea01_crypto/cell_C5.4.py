"""
cell_C5.4 -- EDA: C5 shape check.

Sub-claim (SUBCLAIMS.md, row C5.4):
Is momentum present only at extreme imbalance or across the full range?
Decile-dummy vs linear-in-ratio, same design as C1.5.

Falsified if decile-dummy model does not beat linear-in-ratio by >=10 percentage points of R^2
at EVERY one of the 4 pre-registered C5 horizons (5/15/30/60 min) -- no single headline horizon
exists for C5 (SUBCLAIMS.md's own C5 PIT-rule row), so the verdict is built from the whole curve:
supported if ANY trustworthy horizon clears the 10pp bar, refuted only if NONE do.

Rule pre-registered in cell_C5.4_rule.md before this file was written.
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
CELL = "C5.4"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 inclusive

HORIZONS = {"5min": 1, "15min": 3, "30min": 6, "60min": 12}   # C5's own pre-registered grid
N_DECILES = 10
MIN_PERIODS_Q = 7000          # ~29 days of non-missing 5-min bars at ~85% coverage
MIN_BUCKET_N = 1000
R2_GAIN_BAR = 0.10

# ---------------------------------------------------------------------------
# 1. Load -- everything through the guard. Raw ratio, no smoothing.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_taker_long_short_vol_ratio"], with_funding=False)
df = df[(df.index >= EXPLORE_START) & (df.index < EXPLORE_END)]
print("explore rows:", len(df), " span:", df.index.min(), "->", df.index.max())

ratio = df["sum_taker_long_short_vol_ratio"].astype(float)
coverage = float(ratio.notna().mean())
print(f"sum_taker_long_short_vol_ratio coverage in explore: {coverage*100:.2f}%")

# ---------------------------------------------------------------------------
# 2. Point-in-time decile labels on the ratio's own non-missing observation
#    sequence (native 5-min frequency -- no downsampling needed, unlike C3.6's
#    8-hourly funding row), via expanding quantile thresholds, no lookahead.
# ---------------------------------------------------------------------------
non_missing = ratio.dropna()
print("non-missing ratio observations:", len(non_missing))

quantile_levels = [i / N_DECILES for i in range(1, N_DECILES)]   # 0.1..0.9
thresholds = pd.DataFrame(
    {q: non_missing.expanding(min_periods=MIN_PERIODS_Q).quantile(q) for q in quantile_levels},
    index=non_missing.index,
)

vals = non_missing.values.reshape(-1, 1)
thresh_vals = thresholds.values
valid_mask = thresholds.notna().all(axis=1).values
with np.errstate(invalid="ignore"):
    decile_counts = (vals > thresh_vals).sum(axis=1).astype(float)
decile_counts[~valid_mask] = np.nan

decile = pd.Series(decile_counts, index=non_missing.index, name="ratio_decile")
print("decile labels: n valid =", int(decile.notna().sum()),
      " distinct labels =", sorted(decile.dropna().unique()))

# reindex decile back onto the full explore panel (NaN at missing-ratio bars
# and at the pre-warm-up bars -- both excluded later, same convention as ratio itself)
df = df.assign(ratio_decile=decile.reindex(df.index))

# ---------------------------------------------------------------------------
# 3. Forward returns at 5/15/30/60 min, entry_lag=1; compare linear vs
#    decile-dummy R^2 at EACH horizon (no headline horizon for C5).
# ---------------------------------------------------------------------------
def r2_linear(x, y):
    r = np.corrcoef(x, y)[0, 1]
    return r ** 2


def r2_decile(dec, y):
    grand_mean = y.mean()
    ss_tot = ((y - grand_mean) ** 2).sum()
    group_means = y.groupby(dec).transform("mean")
    ss_within = ((y - group_means) ** 2).sum()
    return 1.0 - ss_within / ss_tot


results = []
bucket_tables = {}
for label, hz in HORIZONS.items():
    fwd = G.forward_return(df, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    both = pd.concat([ratio.reindex(df.index), df["ratio_decile"], fwd], axis=1).dropna()
    both.columns = ["ratio", "decile", "fwd"]
    n = len(both)

    r2_lin = r2_linear(both["ratio"].values, both["fwd"].values)
    r2_dec = r2_decile(both["decile"], both["fwd"])
    gain = r2_dec - r2_lin

    bucket_counts = both.groupby("decile").size()
    bucket_means = both.groupby("decile")["fwd"].mean()
    n_buckets_present = bucket_counts.shape[0]
    min_bucket_n = int(bucket_counts.min()) if n_buckets_present else 0
    trustworthy = (n_buckets_present == N_DECILES) and (min_bucket_n >= MIN_BUCKET_N)
    bucket_tables[label] = pd.DataFrame({"n": bucket_counts, "mean_fwd": bucket_means})

    results.append({
        "horizon": label, "bars": hz, "n": n,
        "r2_linear": r2_lin, "r2_decile": r2_dec, "gain_pp": gain,
        "n_buckets_present": n_buckets_present, "min_bucket_n": min_bucket_n,
        "beats_by_0.10": gain >= R2_GAIN_BAR,
        "trustworthy": trustworthy,
    })

res_df = pd.DataFrame(results)
print("\n=== C5.4 result table (explore, BTC, raw ratio, all 4 pre-registered horizons) ===")
print(res_df.to_string(index=False))

for label in HORIZONS:
    print(f"\n=== decile bucket table, horizon {label} ===")
    print(bucket_tables[label].to_string())

# ---------------------------------------------------------------------------
# 4. Verdict -- OR-across-the-curve for supported, AND-across-the-curve for
#    refuted, per cell_C5.4_rule.md (no single pre-registered headline horizon
#    exists for C5's sweep).
# ---------------------------------------------------------------------------
trustworthy_rows = res_df[res_df["trustworthy"]]
if len(trustworthy_rows) == 0:
    verdict = "INCONCLUSIVE"
    reason = "No horizon has 10/10 populated deciles with every bucket n>=1,000 -- decile side untrustworthy everywhere."
    supporting_horizons = []
elif trustworthy_rows["beats_by_0.10"].any():
    verdict = "SUPPORTED"
    supporting_horizons = trustworthy_rows.loc[trustworthy_rows["beats_by_0.10"], "horizon"].tolist()
    reason = f"Decile-dummy beats linear-in-ratio by >=10pp at horizon(s) {supporting_horizons} (of {len(trustworthy_rows)} trustworthy horizons)."
else:
    verdict = "REFUTED"
    supporting_horizons = []
    reason = f"Decile-dummy does not beat linear-in-ratio by >=10pp at any of the {len(trustworthy_rows)} trustworthy horizon(s)."

print(f"\nVerdict per pre-registered rule (full 4-horizon curve): {verdict}")
print(f"REASON: {reason}")

res_df.to_csv(f"{RUN}/cell_{CELL}_results.csv", index=False)
for label in HORIZONS:
    bucket_tables[label].to_csv(f"{RUN}/cell_{CELL}_decile_buckets_{label}.csv")

# ---------------------------------------------------------------------------
# 5. Plot -- mean forward return by decile bucket, one panel per horizon,
#    titled with the takeaway and the number.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, (label, hz) in zip(axes.ravel(), HORIZONS.items()):
    bt = bucket_tables[label].sort_index()
    row = res_df[res_df["horizon"] == label].iloc[0]
    colors = ["#d62728" if d in (0, N_DECILES - 1) else "#1f77b4" for d in bt.index]
    ax.bar(bt.index.astype(int), bt["mean_fwd"] * 1e4, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("ratio decile (0=most sell-heavy .. 9=most buy-heavy)")
    ax.set_ylabel("mean fwd return, bp")
    ax.set_title(f"{label}: gain={row['gain_pp']*100:.2f}pp (R2_lin={row['r2_linear']:.5f}, "
                 f"R2_dec={row['r2_decile']:.5f})", fontsize=9)

verdict_lower = verdict.lower()
if verdict == "SUPPORTED":
    headline_bit = f"beats by >=10pp at {supporting_horizons}"
elif verdict == "REFUTED":
    max_gain = res_df["gain_pp"].max()
    headline_bit = f"max gain across curve only {max_gain*100:.2f}pp vs 10pp bar"
else:
    headline_bit = "no trustworthy horizon"
fig.suptitle(f"C5.4 {verdict_lower}: decile-dummy vs linear-in-ratio, {headline_bit} (BTC, explore, raw ratio)",
             fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plot_path = f"{RUN}/plots/cell_{CELL}_decile_vs_linear.png"
plt.savefig(plot_path, dpi=140)
print("\nsaved plot:", plot_path)
