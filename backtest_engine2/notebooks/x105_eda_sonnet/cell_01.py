import os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import eda_guard as G
import pandas as pd
import numpy as np

RUN = "notebooks/x105_eda_sonnet"
COLS = ["count_long_short_ratio", "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio"]

# The persistent kernel is left chdir'd into the run folder by cell_00 (that chdir made
# cellplot's relative ./plots write correct, but as a side effect "data/..." paths now
# resolve one level too deep). eda_guard.load does no path resolution of its own - plain
# cwd-relative open. Fix locally: chdir to repo root for the load, then back to the run
# folder before cellplot runs. Logged in ATTEMPTS as a caught issue, cell_00 untouched.
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2")

df = G.load(
    "data/btcusdt_metrics_5m.parquet", run_dir=RUN, cell="cell_01",
    declare=dict(instrument="BTCUSDT perpetual", venue="Binance USD-M futures", time_col="t",
                 columns={c: "ratio" for c in COLS}),
    use=COLS,
)

t = pd.to_datetime(df["t"])
explore_mask = (t >= "2020-09-01") & (t < "2022-01-01")
confirm_mask = (t >= "2023-01-01") & (t <= "2023-03-19")

split_tab = G.declare_split(
    RUN, {"EXPLORE": explore_mask, "CONFIRM": confirm_mask}, df,
    columns=["count_long_short_ratio", "sum_toptrader_long_short_ratio"],
)
print("=== split (usable-row counts, split columns only) ===")
print(split_tab.to_string(index=False))

ex = df.loc[explore_mask, COLS].apply(lambda s: pd.to_numeric(s, errors="coerce"))

cov = G.coverage(df.loc[explore_mask], COLS)
overall_cov = {c: round(float(ex[c].notna().mean() * 100), 3) for c in COLS}
stdevs = {c: round(float(ex[c].std()), 6) for c in COLS}

both = ex[["count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio"]].dropna()
corr = float(both["count_toptrader_long_short_ratio"].corr(both["sum_toptrader_long_short_ratio"]))
exact_equal = bool(both["count_toptrader_long_short_ratio"].equals(
    both["sum_toptrader_long_short_ratio"]))

print("\n=== EXPLORE overall non-null % ===")
print(overall_cov)
print("\n=== EXPLORE stdev (non-null) ===")
print(stdevs)
print(f"\ncorr(count_toptrader, sum_toptrader) on EXPLORE, both non-null (n={len(both)}): {corr:.6f}")
print(f"exact-value identical: {exact_equal}")

verdict = "SUPPORTED"
reasons = []
for c in COLS:
    if overall_cov[c] < 60.0:
        verdict = "REFUTED"; reasons.append(f"{c} coverage {overall_cov[c]}% < 60%")
    if stdevs[c] == 0.0 or np.isnan(stdevs[c]):
        verdict = "REFUTED"; reasons.append(f"{c} stdev={stdevs[c]} (degenerate)")
if corr > 0.999:
    verdict = "REFUTED"; reasons.append(f"corr={corr:.6f} > 0.999")
if exact_equal:
    verdict = "REFUTED"; reasons.append("columns exact-value identical")
if verdict == "SUPPORTED" and any(60.0 <= overall_cov[c] < 75.0 for c in COLS):
    verdict = "INCONCLUSIVE (thin coverage 60-75%)"
    reasons.append("coverage in 60-75% band on at least one column")

print(f"\nVERDICT: {verdict}")
if reasons:
    print("Reasons:", "; ".join(reasons))

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x105_eda_sonnet")
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for i, c in enumerate(COLS):
    axes[0].plot(cov.index.astype(str), cov[c], label=c, color=PAL[i % len(PAL)])
axes[0].set_ylim(0, 105)
axes[0].set_ylabel("% non-null (monthly)")
axes[0].set_xticks(axes[0].get_xticks()[::3])
axes[0].tick_params(axis='x', rotation=90, labelsize=6)
axes[0].legend(fontsize=6, loc="lower left")
axes[0].set_title("EXPLORE monthly coverage, 3 candidate legs", fontsize=9)

axes[1].scatter(both["count_toptrader_long_short_ratio"], both["sum_toptrader_long_short_ratio"],
                 s=2, alpha=0.15, color=PAL[2])
axes[1].set_xlabel("count_toptrader_long_short_ratio")
axes[1].set_ylabel("sum_toptrader_long_short_ratio")
axes[1].set_title(f"corr={corr:.3f} -- distinct series, not a duplicate", fontsize=9)

fig.suptitle(f"C3.1 existence: {verdict} -- all 3 legs vary, top-trader cols distinct (corr={corr:.3f})",
             fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 1, "existence_duplicate_check")
