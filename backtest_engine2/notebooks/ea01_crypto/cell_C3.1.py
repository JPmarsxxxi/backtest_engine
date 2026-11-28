"""
cell_C3.1 — EDA: C3 existence check.

Sub-claim (SUBCLAIMS.md, row C3.1):
Raw Spearman IC between `funding` (BTC, causal expanding z) and forward BTC perp return
exists at 8h/24h/48h on explore.

Falsified if |IC| < 0.03 at all three horizons on explore.

Rule pre-registered in cell_C3.1_rule.md before this file was written.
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
CELL = "C3.1"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")   # BTC discovery start, informational only
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")     # explore is 2020-09-01 -> 2022-12-31 inclusive

HORIZONS_H = {"8h": 96, "24h": 288, "48h": 576}         # 5-min bars per horizon
IC_THRESHOLD = 0.03
MIN_PERIODS_Z = 90   # ~30 days at 3 prints/day, before the seal-clipped funding series

# ---------------------------------------------------------------------------
# 1. Load raw funding (8-hourly, BTC), discovery-clipped by the guard already.
# ---------------------------------------------------------------------------
fund_raw = G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])
print("funding raw span:", fund_raw.index.min(), "->", fund_raw.index.max(), "rows:", len(fund_raw))

# ---------------------------------------------------------------------------
# 2. Causal expanding z-score on the 8-hourly print series itself (no lookahead:
#    each z uses only that print and everything published strictly before it).
# ---------------------------------------------------------------------------
f = fund_raw["funding"].astype(float)
exp_mean = f.expanding(min_periods=MIN_PERIODS_Z).mean().shift(1)   # mean up to PRIOR print
exp_std = f.expanding(min_periods=MIN_PERIODS_Z).std(ddof=0).shift(1)
# include the current print in the mean/std used to z it (point-in-time: at the moment print t
# arrives, we know print t) -> recompute inclusive-of-t mean/std explicitly, still no future data.
exp_mean_incl = f.expanding(min_periods=MIN_PERIODS_Z).mean()
exp_std_incl = f.expanding(min_periods=MIN_PERIODS_Z).std(ddof=0)
z = (f - exp_mean_incl) / exp_std_incl
z = z.replace([np.inf, -np.inf], np.nan)
z.name = "funding_z_expanding"
print("z-funding: first valid", z.first_valid_index(), " n valid:", z.notna().sum(), "/", len(z))

# ---------------------------------------------------------------------------
# 3. BTC 5-minute panel (bar_close only needed), discovery-clipped by the guard.
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["c"], with_funding=False)

# Align z onto the 5-minute grid: last PUBLISHED value only (ffill), same alignment rule
# guard.panel(with_funding=True) uses internally for the raw column (DATA_CARD.md #3).
z_5m = z.reindex(panel.index, method="ffill")
panel = panel.assign(funding_z=z_5m)

# ---------------------------------------------------------------------------
# 4. Slice to EXPLORE only.
# ---------------------------------------------------------------------------
explore = panel[panel.index < EXPLORE_END].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())
print("funding_z coverage in explore: %.2f%%" % (explore["funding_z"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 5. Forward returns at 8h/24h/48h, entry_lag=1 bar (guard-enforced minimum).
# ---------------------------------------------------------------------------
results = []
fwd_series = {}
for label, hz in HORIZONS_H.items():
    fwd = G.forward_return(explore, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    fwd_series[label] = fwd
    both = pd.concat([explore["funding_z"], fwd], axis=1).dropna()
    n = len(both)
    if n > 2:
        ic, p = spearmanr(both["funding_z"], both.iloc[:, 1])
    else:
        ic, p = np.nan, np.nan
    # informational-only effective-t using raw n (overlapping bars inflate this; not the decision rule)
    t_naive = ic * np.sqrt(max(n - 2, 0)) / np.sqrt(max(1 - ic ** 2, 1e-12)) if n > 2 else np.nan
    results.append({"horizon": label, "bars": hz, "n": n, "spearman_IC": ic,
                     "p_value": p, "t_naive_overlapping": t_naive,
                     "abs_IC": abs(ic), "clears_0.03": abs(ic) >= IC_THRESHOLD})

res_df = pd.DataFrame(results)
print("\n=== C3.1 result table (explore, BTC) ===")
print(res_df.to_string(index=False))

any_clears = bool(res_df["clears_0.03"].any())
verdict = "SUPPORTED" if any_clears else "REFUTED"
print(f"\nVerdict per pre-registered rule: {verdict} "
      f"(supported if |IC|>=0.03 at >=1 horizon; refuted if |IC|<0.03 at all three)")

res_df.to_csv(f"{RUN}\\cell_{CELL}_results.csv", index=False)

# ---------------------------------------------------------------------------
# 6. Plot.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
colors = ["#1f77b4" if c else "#d62728" for c in res_df["clears_0.03"]]
bars = ax.bar(res_df["horizon"], res_df["spearman_IC"], color=colors)
ax.axhline(IC_THRESHOLD, color="gray", linestyle="--", linewidth=1, label="+0.03 threshold")
ax.axhline(-IC_THRESHOLD, color="gray", linestyle="--", linewidth=1, label="-0.03 threshold")
ax.axhline(0, color="black", linewidth=0.8)
for b, ic, n in zip(bars, res_df["spearman_IC"], res_df["n"]):
    ax.text(b.get_x() + b.get_width() / 2, ic + (0.001 if ic >= 0 else -0.003),
            f"{ic:.4f}\nn={n:,}", ha="center", va="bottom" if ic >= 0 else "top", fontsize=8)
max_abs_ic = res_df["abs_IC"].max()
title_verdict = "supported" if any_clears else "refuted"
ax.set_title(f"C3.1 {title_verdict}: max |IC| = {max_abs_ic:.4f} vs 0.03 bar "
             f"(funding z -> fwd BTC return, explore)", fontsize=10)
ax.set_ylabel("Spearman IC (funding expanding-z vs forward return)")
ax.legend(fontsize=8)
plt.tight_layout()
plot_path = f"{RUN}\\plots\\cell_{CELL}_ic_by_horizon.png"
plt.savefig(plot_path, dpi=150)
print("saved plot:", plot_path)
