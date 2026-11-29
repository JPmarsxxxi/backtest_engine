"""
cell_C1.5 -- EDA: C1 shape check.

Sub-claim (SUBCLAIMS.md, row C1.5):
Is the reversal linear across deciles or extreme-decile-only (a tail effect)?
Regress forward return on raw z (linear) vs decile dummies (nonparametric), compare fit.

Falsified if decile-dummy model does not beat linear-in-z by >=10% variance explained
(percentage points of R^2), at the pre-registered headline 12h horizon.

Rule pre-registered in cell_C1.5_rule.md before this file was written.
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
CELL = "C1.5"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")   # BTC discovery start, informational only
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

Z_WINDOW_BARS = 2016      # 7 days at 5-minute bars, pre-registered lookback (SUBCLAIMS.md C1 PIT rule)
Z_MIN_PERIODS = 288       # 1 day warm-up floor before first z is emitted
HORIZONS_H = {"6h": 72, "12h": 144, "24h": 288}
HEADLINE_HORIZON = "12h"
N_DECILES = 10
MIN_BUCKET_N = 1000
R2_GAIN_BAR = 0.10

# ---------------------------------------------------------------------------
# 1. Load BTC panel: raw ratio + price, discovery-clipped by the guard already.
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
                 with_funding=False)
print("panel span:", panel.index.min(), "->", panel.index.max(), "rows:", len(panel))
print("count_long_short_ratio coverage (full discovery): %.2f%%" %
      (panel["count_long_short_ratio"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 2. 7-day trailing causal z-score of the raw ratio (inclusive of bar t) --
#    identical construction to cell_C1.1 / cell_C1.4.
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
# 4. Static decile cut, computed once from the full explore-window distribution
#    of the (already-causal, trailing) z-score -- same convention cell_C1.4_rule.md
#    already established for this exact z-score (extended from 5 to 10 buckets).
# ---------------------------------------------------------------------------
explore["decile"] = pd.qcut(explore["ratio_z_7d"], N_DECILES, labels=list(range(N_DECILES)))
dec_counts = explore["decile"].value_counts().sort_index()
print("\ndecile counts (full explore sample, all bars):")
print(dec_counts.to_string())

# ---------------------------------------------------------------------------
# 5. Forward returns at 6h/12h/24h, entry_lag=1; compare linear vs decile-dummy
#    R^2 at each horizon (12h is the pre-registered headline, matching C1.4).
# ---------------------------------------------------------------------------
def r2_linear(x, y):
    rr = np.corrcoef(x, y)[0, 1]
    return rr ** 2

def r2_decile(dec, y):
    grand_mean = y.mean()
    ss_tot = ((y - grand_mean) ** 2).sum()
    group_means = y.groupby(dec, observed=True).transform("mean")
    ss_within = ((y - group_means) ** 2).sum()
    return 1.0 - ss_within / ss_tot

results = []
bucket_tables = {}
for label, hz in HORIZONS_H.items():
    fwd = G.forward_return(explore, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    both = pd.concat([explore["ratio_z_7d"], explore["decile"], fwd], axis=1).dropna()
    both.columns = ["z", "decile", "fwd"]
    n = len(both)

    r2_lin = r2_linear(both["z"].values, both["fwd"].values)
    r2_dec = r2_decile(both["decile"], both["fwd"])
    gain = r2_dec - r2_lin

    bucket_counts = both.groupby("decile", observed=True).size()
    bucket_means = both.groupby("decile", observed=True)["fwd"].mean()
    n_buckets_present = bucket_counts.shape[0]
    min_bucket_n = int(bucket_counts.min()) if n_buckets_present else 0
    bucket_tables[label] = pd.DataFrame({"n": bucket_counts, "mean_fwd": bucket_means})

    results.append({
        "horizon": label, "bars": hz, "n": n,
        "r2_linear": r2_lin, "r2_decile": r2_dec, "gain_pp": gain,
        "n_buckets_present": n_buckets_present, "min_bucket_n": min_bucket_n,
        "beats_by_0.10": gain >= R2_GAIN_BAR,
        "buckets_trustworthy": (n_buckets_present == N_DECILES) and (min_bucket_n >= MIN_BUCKET_N),
    })

res_df = pd.DataFrame(results)
print("\n=== C1.5 result table (explore, BTC) ===")
print(res_df.to_string(index=False))

print("\n=== decile bucket table, headline horizon (%s) ===" % HEADLINE_HORIZON)
print(bucket_tables[HEADLINE_HORIZON].to_string())

head = res_df[res_df["horizon"] == HEADLINE_HORIZON].iloc[0]
if not head["buckets_trustworthy"]:
    verdict = "INCONCLUSIVE"
elif head["beats_by_0.10"]:
    verdict = "SUPPORTED"
else:
    verdict = "REFUTED"

print(f"\nVerdict per pre-registered rule at headline horizon {HEADLINE_HORIZON}: {verdict}")
print(f"  R2_linear={head['r2_linear']:.6f}  R2_decile={head['r2_decile']:.6f}  "
      f"gain={head['gain_pp']:.6f} (bar={R2_GAIN_BAR})  "
      f"buckets_present={head['n_buckets_present']}/{N_DECILES}  min_bucket_n={head['min_bucket_n']}")

res_df.to_csv(f"{RUN}\\cell_{CELL}_results.csv", index=False)
bucket_tables[HEADLINE_HORIZON].to_csv(f"{RUN}\\cell_{CELL}_decile_buckets_{HEADLINE_HORIZON}.csv")

# ---------------------------------------------------------------------------
# 6. Plot: mean forward return by decile bucket at the headline horizon,
#    titled with the takeaway and the number.
# ---------------------------------------------------------------------------
bt = bucket_tables[HEADLINE_HORIZON].sort_index()
fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#d62728" if d in (0, N_DECILES - 1) else "#1f77b4" for d in bt.index]
ax.bar(bt.index.astype(int), bt["mean_fwd"] * 1e4, color=colors)
ax.axhline(0, color="black", linewidth=0.8)
for d, row in bt.iterrows():
    ax.text(int(d), row["mean_fwd"] * 1e4, f"n={int(row['n']):,}", ha="center",
            va="bottom" if row["mean_fwd"] >= 0 else "top", fontsize=7, rotation=90)
ax.set_xlabel("7d-z decile of count_long_short_ratio (0=lowest/most net-short .. 9=highest/most net-long)")
ax.set_ylabel("mean forward return, bp (12h horizon)")
verdict_lower = verdict.lower()
ax.set_title(f"C1.5 {verdict_lower}: decile-dummy R2 beats linear-in-z by "
             f"{head['gain_pp']*100:.2f}pp vs 10pp bar (12h, explore)", fontsize=10)
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_decile_vs_linear.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
