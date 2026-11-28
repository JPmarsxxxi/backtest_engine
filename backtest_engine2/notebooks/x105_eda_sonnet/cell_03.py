import os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import eda_guard as G
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

RUN = "notebooks/x105_eda_sonnet"
RETAIL = "count_long_short_ratio"
TOP = "sum_toptrader_long_short_ratio"
COLS = [RETAIL, TOP]

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2")

df = G.load(
    "data/btcusdt_metrics_5m.parquet", run_dir=RUN, cell="cell_03",
    declare=dict(instrument="BTCUSDT perpetual", venue="Binance USD-M futures", time_col="t",
                 columns={c: "ratio" for c in COLS}),
    use=COLS,
)

t = pd.to_datetime(df["t"])
explore_mask = (t >= "2020-09-01") & (t < "2022-01-01")  # same EXPLORE window as cell_01/cell_02
ex = df.loc[explore_mask].copy()
ex["t"] = pd.to_datetime(ex["t"])
ex = ex.sort_values("t").reset_index(drop=True)

retail = pd.to_numeric(ex[RETAIL], errors="coerce")
top = pd.to_numeric(ex[TOP], errors="coerce")
both_valid = retail.notna() & top.notna()
n_joint = int(both_valid.sum())

# --- raw-level correlation (context only; not the decision variable) ---
r_raw = retail[both_valid]
t_raw = top[both_valid]
pear_raw, pear_raw_p = pearsonr(r_raw, t_raw)
spear_raw, spear_raw_p = spearmanr(r_raw, t_raw)

# --- rolling z-score, window=2016 bars (~7 days), fixed ex ante (cell_03_rule.md) ---
WIN = 2016
z_retail = (retail - retail.rolling(WIN, min_periods=WIN).mean()) / retail.rolling(WIN, min_periods=WIN).std()
z_top = (top - top.rolling(WIN, min_periods=WIN).mean()) / top.rolling(WIN, min_periods=WIN).std()

z_valid = z_retail.notna() & z_top.notna()
n_z = int(z_valid.sum())
pear_z, pear_z_p = pearsonr(z_retail[z_valid], z_top[z_valid])
spear_z, spear_z_p = spearmanr(z_retail[z_valid], z_top[z_valid])

print("=== C3.2 assumption: legs not redundant, EXPLORE ===")
print(f"joint non-null bars (raw): {n_joint} | after {WIN}-bar rolling z-score warmup: {n_z}")
print(f"\nraw levels     : pearson={pear_raw:.4f} (p={pear_raw_p:.2e}) | spearman={spear_raw:.4f} (p={spear_raw_p:.2e})")
print(f"rolling z-score: pearson={pear_z:.4f} (p={pear_z_p:.2e}) | spearman={spear_z:.4f} (p={spear_z_p:.2e})")
print(f"\n(reference: #045 tier-3 fresh-in-a-prior-run corr = -0.120; raw-vs-z pearson gap = {pear_z - pear_raw:.4f})")

# --- verdict, pre-committed in cell_03_rule.md, decided on rolling z-score pearson ---
corr_decision = pear_z
if corr_decision > 0.5:
    verdict = "REFUTED"
elif corr_decision <= -0.05:
    verdict = "SUPPORTED"
else:
    verdict = "INCONCLUSIVE"

print(f"\nVERDICT: {verdict}  (decision variable corr(z-rolling)={corr_decision:.4f})")

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x105_eda_sonnet")
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

axes[0].scatter(z_retail[z_valid], z_top[z_valid], s=2, alpha=0.15, color=PAL[0])
axes[0].set_xlabel("z(retail lean), 7d rolling", fontsize=8)
axes[0].set_ylabel("z(top-trader lean), 7d rolling", fontsize=8)
axes[0].set_title(f"rolling-z scatter, pearson={pear_z:.3f}", fontsize=9)
axes[0].axhline(0, color=GRAY, lw=0.5)
axes[0].axvline(0, color=GRAY, lw=0.5)

labels = ["raw pearson", "raw spearman", "z-roll pearson", "z-roll spearman"]
vals = [pear_raw, spear_raw, pear_z, spear_z]
bar_colors = [PAL[1], PAL[1], PAL[2], PAL[2]]
axes[1].bar(np.arange(4), vals, color=bar_colors)
axes[1].set_xticks(np.arange(4))
axes[1].set_xticklabels(labels, fontsize=7, rotation=20)
axes[1].axhline(0.5, color=GRAY, ls="--", lw=0.8, label="REFUTED >+0.5")
axes[1].axhline(-0.05, color=GRAY, ls=":", lw=0.8, label="SUPPORTED <=-0.05")
axes[1].axhline(-0.120, color="red", ls="-.", lw=0.8, label="#045 tier-3 ref: -0.120")
axes[1].legend(fontsize=6)
axes[1].set_title("retail vs top-trader lean correlation, 4 measures", fontsize=9)

fig.suptitle(f"C3.2 assumption: {verdict} -- corr(z-rolling, 7d)={pear_z:.3f} vs pre-committed thresholds",
             fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 3, "redundancy_correlation")
