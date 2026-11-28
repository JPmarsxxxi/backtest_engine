"""
cell_C3.6 -- EDA: C3 shape check.

Sub-claim (SUBCLAIMS.md, row C3.6):
Linear-in-funding vs extreme-decile-only reversal (same design as C1.5).

Falsified if decile-dummy model does not beat linear-in-funding by >=10% variance explained
(percentage points of R^2), at the pre-registered headline 8h horizon.

Rule pre-registered in cell_C3.6_rule.md before this file was written.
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
CELL = "C3.6"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 inclusive

HORIZONS_H = {"8h": 96, "24h": 288, "48h": 576}
HEADLINE_HORIZON = "8h"
MIN_PERIODS_Z = 90          # same as C3.1: ~30 days at 3 prints/day
N_DECILES = 10
MIN_BUCKET_N = 1000
R2_GAIN_BAR = 0.10

# ---------------------------------------------------------------------------
# 1. Raw funding (8-hourly, BTC), discovery-clipped by the guard already.
# ---------------------------------------------------------------------------
fund_raw = G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])
print("funding raw span:", fund_raw.index.min(), "->", fund_raw.index.max(), "rows:", len(fund_raw))

f = fund_raw["funding"].astype(float)

# ---------------------------------------------------------------------------
# 2. Causal expanding z-score, inclusive of current print -- identical
#    construction to cell_C3.1, reused for consistency across every C3 row.
# ---------------------------------------------------------------------------
exp_mean_incl = f.expanding(min_periods=MIN_PERIODS_Z).mean()
exp_std_incl = f.expanding(min_periods=MIN_PERIODS_Z).std(ddof=0)
z = (f - exp_mean_incl) / exp_std_incl
z = z.replace([np.inf, -np.inf], np.nan)
z.name = "funding_z_expanding"
print("z-funding: first valid", z.first_valid_index(), " n valid:", z.notna().sum(), "/", len(z))

# ---------------------------------------------------------------------------
# 3. Point-in-time decile labels on the PRINT series itself (not the ffilled
#    5-min panel), via expanding quantile thresholds, inclusive of current
#    print -- no lookahead into the cut construction (same PIT principle as
#    C2's expanding-window terciles).
# ---------------------------------------------------------------------------
quantile_levels = [i / N_DECILES for i in range(1, N_DECILES)]   # 0.1..0.9
thresholds = pd.DataFrame({q: z.expanding(min_periods=MIN_PERIODS_Z).quantile(q) for q in quantile_levels})

def decile_label(row_z, row_thresh):
    if pd.isna(row_z) or row_thresh.isna().all():
        return np.nan
    return int((row_z > row_thresh.values).sum())  # 0..9

decile = pd.Series(index=z.index, dtype=float)
valid_mask = z.notna() & thresholds.notna().all(axis=1)
for idx in z.index[valid_mask]:
    decile.loc[idx] = decile_label(z.loc[idx], thresholds.loc[idx])
decile.name = "funding_decile"
print("decile labels: n valid =", decile.notna().sum(), " distinct labels =", sorted(decile.dropna().unique()))

# ---------------------------------------------------------------------------
# 4. BTC 5-minute panel, discovery-clipped by the guard.
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["c"], with_funding=False)

z_5m = z.reindex(panel.index, method="ffill")
decile_5m = decile.reindex(panel.index, method="ffill")
panel = panel.assign(funding_z=z_5m, funding_decile=decile_5m)

# ---------------------------------------------------------------------------
# 5. Slice to EXPLORE only.
# ---------------------------------------------------------------------------
explore = panel[panel.index < EXPLORE_END].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())
print("funding_z coverage in explore: %.2f%%" % (explore["funding_z"].notna().mean() * 100))
print("funding_decile coverage in explore: %.2f%%" % (explore["funding_decile"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 6. Forward returns at 8h/24h/48h, entry_lag=1; compare linear vs decile-
#    dummy R^2 at each horizon (8h is the pre-registered headline).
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
for label, hz in HORIZONS_H.items():
    fwd = G.forward_return(explore, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    both = pd.concat([explore["funding_z"], explore["funding_decile"], fwd], axis=1).dropna()
    both.columns = ["z", "decile", "fwd"]
    n = len(both)

    r2_lin = r2_linear(both["z"].values, both["fwd"].values)
    r2_dec = r2_decile(both["decile"], both["fwd"])
    gain = r2_dec - r2_lin

    bucket_counts = both.groupby("decile").size()
    bucket_means = both.groupby("decile")["fwd"].mean()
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
print("\n=== C3.6 result table (explore, BTC) ===")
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
# 7. Plot: mean forward return by decile bucket at the headline horizon,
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
ax.set_xlabel("funding-z decile (0=most negative .. 9=most positive)")
ax.set_ylabel("mean forward return, bp (8h horizon)")
verdict_lower = verdict.lower()
ax.set_title(f"C3.6 {verdict_lower}: decile-dummy R2 beats linear-in-funding by "
             f"{head['gain_pp']*100:.2f}pp vs 10pp bar (8h, explore)", fontsize=10)
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_decile_vs_linear.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
