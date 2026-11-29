"""Cell 12 (D5) - R's movers are not the top traders.

R^2 of Delta-log count_long_short_ratio regressed on Delta-log
count_toptrader_long_short_ratio. Decision k = 1h. Descriptive, predictor-vs-predictor,
runs on all of TRAIN (no forward return, no explore/confirm split needed).
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")

import numpy as np
import pandas as pd
import eda_guard as G
from cellplot import cellplot, PAL, GRAY, DIV, setup

setup()

RUN_DIR = "notebooks/x104_sonnet_probe"
CELL = "cell_12"

df = G.load(
    "data/btcusdt_metrics_5m.parquet",
    run_dir=RUN_DIR,
    cell=CELL,
    declare=dict(
        instrument="BTCUSDT perpetual",
        venue="Binance USD-M futures",
        time_col="t",
        columns={
            "count_long_short_ratio": "ratio",
            "count_toptrader_long_short_ratio": "ratio",
        },
    ),
    use=["count_long_short_ratio", "count_toptrader_long_short_ratio"],
)

df = df.sort_values("t").drop_duplicates(subset="t").set_index("t")
R = df["count_long_short_ratio"].astype(float)
T = df["count_toptrader_long_short_ratio"].astype(float)
print(f"rows loaded: {len(df):,}  span {df.index.min()} .. {df.index.max()}")
print(f"non-null R: {R.notna().mean()*100:.2f}%   non-null topcount: {T.notna().mean()*100:.2f}%")

# ----------------------------------------------------------------- helpers

def resample_logdiff(series, minutes):
    """Non-overlapping k-minute bins, last obs per bin, single log-difference per step."""
    s = series.resample(f"{minutes}min").last()
    logs = np.log(s.astype(float))
    return logs.diff()


def ols_r2(x, y):
    """R^2 (and slope, pearson r) of y ~ x with intercept, single predictor OLS."""
    m = x.notna() & y.notna()
    x, y = x[m].to_numpy(), y[m].to_numpy()
    n = len(x)
    if n < 10:
        return dict(n=n, r2=np.nan, slope=np.nan, pearson_r=np.nan)
    xc, yc = x - x.mean(), y - y.mean()
    ssx = (xc * xc).sum()
    if ssx == 0:
        return dict(n=n, r2=np.nan, slope=np.nan, pearson_r=np.nan)
    slope = (xc * yc).sum() / ssx
    yhat = slope * xc
    ss_res = ((yc - yhat) ** 2).sum()
    ss_tot = (yc * yc).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    denom = np.sqrt(ssx * (yc * yc).sum())
    pearson_r = (xc * yc).sum() / denom if denom > 0 else np.nan
    return dict(n=n, r2=r2, slope=slope, pearson_r=pearson_r)


# ------------------------------------------------------- decision window: k = 1h, by quarter

K_DECISION = 60  # minutes
dR_1h = resample_logdiff(R, K_DECISION)
dT_1h = resample_logdiff(T, K_DECISION)
both_1h = pd.concat([dR_1h.rename("dR"), dT_1h.rename("dT")], axis=1).dropna()
both_1h["quarter"] = both_1h.index.to_period("Q").astype(str)

print("\n=== k=1h, by calendar quarter (read before pooling) ===")
quarter_rows = []
for q, g in both_1h.groupby("quarter"):
    res = ols_r2(g["dT"], g["dR"])
    res["quarter"] = q
    quarter_rows.append(res)
quarter_tab = pd.DataFrame(quarter_rows)[["quarter", "n", "r2", "slope", "pearson_r"]]
quarter_tab["r2"] = quarter_tab["r2"].round(4)
quarter_tab["slope"] = quarter_tab["slope"].round(4)
quarter_tab["pearson_r"] = quarter_tab["pearson_r"].round(4)
print(quarter_tab.to_string(index=False))

pooled_1h = ols_r2(both_1h["dT"], both_1h["dR"])
print(f"\nPooled TRAIN, k=1h: n={pooled_1h['n']:,}  R^2={pooled_1h['r2']:.4f}  "
      f"slope={pooled_1h['slope']:.4f}  pearson_r={pooled_1h['pearson_r']:.4f}")

# ------------------------------------------------------------- census sweep across k (no decision weight)

K_GRID = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "8h": 480, "24h": 1440}
sweep_rows = []
for label, mins in K_GRID.items():
    dR_k = resample_logdiff(R, mins)
    dT_k = resample_logdiff(T, mins)
    both_k = pd.concat([dR_k.rename("dR"), dT_k.rename("dT")], axis=1).dropna()
    res = ols_r2(both_k["dT"], both_k["dR"])
    res["k"] = label
    sweep_rows.append(res)
sweep_tab = pd.DataFrame(sweep_rows)[["k", "n", "r2", "slope", "pearson_r"]]
sweep_tab["r2"] = sweep_tab["r2"].round(4)
sweep_tab["slope"] = sweep_tab["slope"].round(4)
sweep_tab["pearson_r"] = sweep_tab["pearson_r"].round(4)
print("\n=== census sweep across k (pooled TRAIN; census only, no decision weight) ===")
print(sweep_tab.to_string(index=False))

# ------------------------------------------------------------------- verdict against pre-committed rule

r2_1h = pooled_1h["r2"]
if r2_1h <= 0.05:
    verdict = "SUPPORTED"
elif r2_1h >= 0.20:
    verdict = "REFUTED"
else:
    verdict = "INCONCLUSIVE"
print(f"\nVERDICT (pooled TRAIN, k=1h, R^2={r2_1h:.4f} vs thresholds <=0.05 supported / "
      f">=0.20 refuted): {verdict}")

n_quarters = len(quarter_tab)
n_quarters_low = int((quarter_tab["r2"] <= 0.05).sum())
print(f"Quarter consistency: {n_quarters_low}/{n_quarters} quarters individually at R^2<=0.05")

# --------------------------------------------------------------------------------- plot

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

ax = axes[0]
x = np.arange(len(quarter_tab))
colors = [PAL[0] if v <= 0.05 else (PAL[3] if v < 0.20 else PAL[7]) for v in quarter_tab["r2"]]
ax.bar(x, quarter_tab["r2"], color=colors)
ax.axhline(0.05, color=GRAY, linestyle="--", linewidth=1.1, label="supported <= 0.05")
ax.axhline(0.20, color=PAL[7], linestyle="--", linewidth=1.1, label="refuted >= 0.20")
ax.axhline(r2_1h, color=PAL[6], linestyle="-", linewidth=1.8, label=f"pooled R^2={r2_1h:.3f}")
ax.set_xticks(x)
ax.set_xticklabels(quarter_tab["quarter"], rotation=90, fontsize=7)
ax.set_ylabel("R^2 (k=1h)")
ax.set_title("k=1h R^2 by quarter vs pre-committed thresholds", loc="left", fontsize=11, fontweight="bold")
ax.legend(fontsize=7, loc="upper right")

ax2 = axes[1]
ax2.plot(list(K_GRID.keys()), sweep_tab["r2"], marker="o", color=PAL[0])
ax2.axhline(0.05, color=GRAY, linestyle="--", linewidth=1.1)
ax2.axhline(0.20, color=PAL[7], linestyle="--", linewidth=1.1)
ax2.scatter(["1h"], [r2_1h], color=PAL[6], zorder=5, s=70, label="decision k")
ax2.set_ylabel("R^2 (pooled)")
ax2.set_title("census: R^2 across k (1h is the only decision row)", loc="left", fontsize=11, fontweight="bold")
ax2.legend(fontsize=8)

fig.suptitle(f"D5: top-trader (count) ratio explains {r2_1h*100:.1f}% of R's variance at k=1h -> {verdict}",
             fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])

cellplot(fig, 12, "topcount_r2")
