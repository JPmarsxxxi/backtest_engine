import os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import eda_guard as G
import pandas as pd
import numpy as np

RUN = "notebooks/x105_eda_sonnet"
COLS = ["count_long_short_ratio", "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio"]

# Same kernel-cwd fix as cell_01 (cell_00 left the kernel chdir'd into the run folder for
# cellplot's relative ./plots write; eda_guard.load does no path resolution of its own).
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2")

df = G.load(
    "data/btcusdt_metrics_5m.parquet", run_dir=RUN, cell="cell_02",
    declare=dict(instrument="BTCUSDT perpetual", venue="Binance USD-M futures", time_col="t",
                 columns={c: "ratio" for c in COLS}),
    use=COLS,
)

t = pd.to_datetime(df["t"])
explore_mask = (t >= "2020-09-01") & (t < "2022-01-01")  # same EXPLORE window declared at cell_01
ex = df.loc[explore_mask].copy()
ex["t"] = pd.to_datetime(ex["t"])
ex = ex.sort_values("t").reset_index(drop=True)

# --- cadence sanity: is t actually on a 5-min grid, monotone, no dup timestamps? ---
dt = ex["t"].diff().dropna()
cadence_5min_pct = round(float((dt == pd.Timedelta("5min")).mean() * 100), 3)
monotone = bool(ex["t"].is_monotonic_increasing)
dup_ts = int(ex["t"].duplicated().sum())

results = {}
for c in COLS:
    s = pd.to_numeric(ex[c], errors="coerce")
    valid = s.notna()
    # is-duplicate indicator only defined where both this and previous value are non-null
    prev = s.shift(1)
    both_valid = valid & prev.notna()
    is_dup = (s == prev) & both_valid

    dup_rate = round(float(is_dup[both_valid].mean() * 100), 3)

    # run-length of consecutive exact duplicates (a run starts at a non-dup, extends while dup)
    grp = (~is_dup).cumsum()
    run_len = is_dup.groupby(grp).cumsum()  # 0 at the "fresh" value, then 1,2,3... while repeating
    # bars "inside a stale run" = run_len >= threshold (run_len=k means k prior repeats already)
    pct_run_ge3 = round(float((run_len[both_valid] >= 3).mean() * 100), 3)
    pct_run_ge12 = round(float((run_len[both_valid] >= 12).mean() * 100), 3)
    run_max = int(run_len.max())
    run_median = float(run_len[is_dup].median()) if is_dup.sum() else 0.0
    run_p90 = float(run_len[is_dup].quantile(0.9)) if is_dup.sum() else 0.0

    # autocorrelation of the is-duplicate indicator at fixed lags (1h=12 bars, 1d=288 bars)
    dup_series = is_dup.astype(float)
    dup_series[~both_valid] = np.nan
    ac12 = dup_series.autocorr(lag=12)
    ac288 = dup_series.autocorr(lag=288)

    results[c] = dict(dup_rate=dup_rate, pct_run_ge3=pct_run_ge3, pct_run_ge12=pct_run_ge12,
                       run_max=run_max, run_median=run_median, run_p90=run_p90,
                       ac12=round(float(ac12), 4) if pd.notna(ac12) else None,
                       ac288=round(float(ac288), 4) if pd.notna(ac288) else None)

print("=== cadence sanity, EXPLORE ===")
print(f"t on exact 5min grid: {cadence_5min_pct}% | monotone: {monotone} | duplicate timestamps: {dup_ts}")

print("\n=== per-column duplicate/run-length/autocorr, EXPLORE ===")
for c, r in results.items():
    print(c, r)

# --- verdict, pre-committed in cell_02_rule.md ---
supported_ok, refuted_hit = True, False
refuted_cols = []
for c, r in results.items():
    if not (r["dup_rate"] < 10.0 and r["pct_run_ge12"] < 2.0):
        supported_ok = False
    stale_flag = (r["dup_rate"] >= 40.0) or (r["pct_run_ge12"] >= 20.0)
    periodic_flag = (r["ac12"] is not None) and (r["ac12"] >= 0.3)
    if stale_flag and periodic_flag:
        refuted_hit = True
        refuted_cols.append(c)

if refuted_hit:
    verdict = "REFUTED"
elif supported_ok:
    verdict = "SUPPORTED"
else:
    verdict = "INCONCLUSIVE"

print(f"\nVERDICT: {verdict}")
if refuted_cols:
    print("Refuting columns:", refuted_cols)

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x105_eda_sonnet")
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

bars_x = np.arange(len(COLS))
dup_rates = [results[c]["dup_rate"] for c in COLS]
run_ge12 = [results[c]["pct_run_ge12"] for c in COLS]
axes[0].bar(bars_x - 0.18, dup_rates, width=0.36, label="dup_rate %", color=PAL[0])
axes[0].bar(bars_x + 0.18, run_ge12, width=0.36, label="% bars in run>=12 (>=1h stale)", color=PAL[1])
axes[0].set_xticks(bars_x)
axes[0].set_xticklabels([c.replace("_long_short_ratio", "") for c in COLS], fontsize=7, rotation=15)
axes[0].axhline(10, color=GRAY, ls="--", lw=0.8)
axes[0].axhline(2, color=GRAY, ls=":", lw=0.8)
axes[0].legend(fontsize=6)
axes[0].set_title("Exact-duplicate rate & long-stale-run share", fontsize=9)

ac12_vals = [results[c]["ac12"] for c in COLS]
axes[1].bar(bars_x, ac12_vals, color=PAL[2])
axes[1].axhline(0.3, color=GRAY, ls="--", lw=0.8, label="REFUTED threshold 0.3")
axes[1].set_xticks(bars_x)
axes[1].set_xticklabels([c.replace("_long_short_ratio", "") for c in COLS], fontsize=7, rotation=15)
axes[1].legend(fontsize=6)
axes[1].set_title("Autocorr of is-duplicate indicator, lag=12 (1h)", fontsize=9)

fig.suptitle(f"C3.12 timeliness: {verdict} -- dup_rate/run-length/ACF vs pre-committed thresholds",
             fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 2, "timeliness_duplicate_runlength")
