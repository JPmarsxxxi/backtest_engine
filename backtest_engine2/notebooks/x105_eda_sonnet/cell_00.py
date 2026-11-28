import os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x105_eda_sonnet")  # cellplot writes ./plots
import eda_guard as G
import pandas as pd

RUN = "notebooks/x105_eda_sonnet"
RATIO_COLS = ["count_long_short_ratio", "count_toptrader_long_short_ratio",
              "sum_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"]

candidates = {
    "BTCUSDT perpetual": "data/btcusdt_metrics_5m.parquet",
    "ETHUSDT perpetual": "data/ethusdt_metrics_5m.parquet",
}

results = {}
for instrument, path in candidates.items():
    df = G.load(
        path, run_dir=RUN, cell="cell_00",
        declare=dict(
            instrument=instrument, venue="Binance USD-M futures", time_col="t",
            columns={c: "ratio" for c in RATIO_COLS},
        ),
        use=RATIO_COLS,
    )
    cov = G.coverage(df, RATIO_COLS)
    results[instrument] = dict(df=df, cov=cov)
    print(f"\n=== {instrument} ({path}) ===")
    print(f"rows in TRAIN: {len(df):,}")
    print(f"TRAIN first/last: {df['t'].min()} .. {df['t'].max()}")
    overall = {c: round(float(pd.to_numeric(df[c], errors='coerce').notna().mean()*100), 3) for c in RATIO_COLS}
    print("overall non-null %:", overall)

# unattempted candidates: no metrics file exists for any other symbol
import os
missing = []
for sym in ["SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT"]:
    p = f"data/{sym.lower()}_metrics_5m.parquet"
    if not os.path.exists(p):
        missing.append(sym)
print("\nsymbols with NO local metrics file (not in universe):", missing)

# plot: monthly coverage of the positioning columns for BTC and ETH
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (instrument, res) in zip(axes, results.items()):
    cov = res["cov"]
    for i, c in enumerate(RATIO_COLS):
        ax.plot(cov.index.astype(str), cov[c], label=c, color=PAL[i % len(PAL)])
    ax.set_title(instrument, fontsize=10)
    ax.set_xticks(ax.get_xticks()[::6])
    ax.tick_params(axis='x', rotation=90, labelsize=6)
    ax.set_ylim(0, 105)
axes[0].set_ylabel("% non-null (monthly)")
axes[1].legend(fontsize=7, loc="lower left")
fig.suptitle("Step 0 -- crowd-positioning column coverage, TRAIN window, BTC vs ETH perp (Binance)", fontsize=11, fontweight="bold")
fig.tight_layout()
cellplot(fig, 0, "universe_coverage")
