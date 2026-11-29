# === Cell 7 — Stage 7: Metrics report =========================================================
# Computed on the 1x run (Sharpe is leverage-invariant; the levered runs differ only in scale).
# ann_factor = 504, NOT 252: the panel is ALTERNATING bars, two per session (6,847 bars / 13.6 yrs
# = 503/yr). The 252 default would understate Sharpe by sqrt(2).
#
# 98.4% of return bars are exactly zero (the book holds 108 of 6,847 bars). Checked by hand that
# this does not distort the statistic: per-bar Sharpe 0.0347 x sqrt(504) ~ 0.78 vs the event-based
# 0.287 x sqrt(7.9) = 0.81. They agree, so the bar-series metric is trustworthy for this book.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.metrics import compute_metrics, information_ratio, beta
from cellplot import cellplot, PAL, GRAY

ANN = 504

# ---- benchmarks, aligned to the run's own bars -------------------------------------------------
# Both are GROSS (no costs). Costing them would only widen our advantage: the overnight-every-night
# book trades ~504x/yr against our 16x/yr, so it pays ~31x the spread. Stated, not silently used.
bar_ret = prices["SPX_ON"].pct_change()
bench_on = bar_ret.where(bar_ret.index.hour == 9, 0.0).reindex(result.returns.index)   # hold EVERY night
bench_bh = bar_ret.reindex(result.returns.index)                                        # buy & hold

rep = compute_metrics(
    result.returns, result.equity_curve,
    costs=result.costs, trades=result.trades,
    benchmark=bench_on, ann_factor=ANN, ci_level=0.95,
)

print(rep)
print()
print(f"Sharpe:    {rep.sharpe:.3f}  +/- {rep.sharpe_std:.3f}   "
      f"(95% CI [{rep.sharpe_ci_low:.3f}, {rep.sharpe_ci_high:.3f}])")
print(f"PSR(0):    {rep.psr:.4f}   {'significant' if rep.psr > 0.95 else 'NOT significant'} at 95%")
print(f"MinTRL(0): {rep.min_trl:,.0f} bars vs n_obs {rep.n_obs:,}  "
      f"-> {'POWERED' if rep.min_trl < rep.n_obs else 'UNDERPOWERED'}"
      f"   ({rep.min_trl / 504:.1f} yrs of data needed)")
print(f"turnover:  {rep.turnover:.1f} two-way turns total = {rep.turnover / 13.6:.1f}/yr")

print(f"\nvs LONG-EVERY-NIGHT overnight book (the benchmark that matters):")
print(f"  information ratio {rep.information_ratio:+.3f}   beta {rep.beta:+.4f}")
print(f"vs SPY BUY-AND-HOLD:")
print(f"  information ratio {information_ratio(result.returns, bench_bh, ann_factor=ANN):+.3f}"
      f"   beta {beta(result.returns, bench_bh):+.4f}")

r_ = result.returns.dropna()
print(f"\nskew {r_.skew():+.2f}   kurtosis {r_.kurt():+.2f}  (not report fields; they enter var_term "
      f"and WIDEN the Sharpe CI — the honest direction)")

# ---- §11 validation checklist ------------------------------------------------------------------
chk = [
    ("n_obs == returns.notna().sum()", rep.n_obs == int(result.returns.notna().sum())),
    ("sharpe finite and |sharpe| < 5", np.isfinite(rep.sharpe) and abs(rep.sharpe) < 5),
    ("ci_low < sharpe < ci_high", rep.sharpe_ci_low < rep.sharpe < rep.sharpe_ci_high),
    ("psr in [0,1]", 0 <= rep.psr <= 1),
    ("max_drawdown in [0,1]", 0 <= rep.max_drawdown <= 1),
    ("time_under_water in [0,1]", 0 <= rep.time_under_water <= 1),
    ("longest_underwater <= n_obs", rep.longest_underwater <= rep.n_obs),
    ("total_costs finite", np.isfinite(rep.total_costs)),
    ("min_trl finite (sharpe > 0)", np.isfinite(rep.min_trl)),
]
print("\nVALIDATION (skills/08-metrics.md §11)")
for name, ok in chk:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

yt = rep.yearly_table()
print(f"\nPER-YEAR (a lumpy 8-event book is not summarised by its headline):")
print(yt.to_string())
print(f"\n  positive years {int((yt.total_return > 0).sum())}/{len(yt)}   "
      f"median calendar year {rep.median_cal_year_return:+.2%}")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
rep.plot_sharpe_distribution(ax=ax[0])
ax[0].set_title(f"Sharpe {rep.sharpe:.2f}, 95% CI [{rep.sharpe_ci_low:.2f}, {rep.sharpe_ci_high:.2f}]",
                fontsize=10.5)

cols = np.where(yt.total_return.values > 0, PAL[0], PAL[7])
ax[1].bar(yt.index.astype(str), yt.total_return.values * 100, color=cols)
ax[1].axhline(0, color=GRAY, lw=0.9)
ax[1].set_ylabel("return (%)")
ax[1].set_title(f"{int((yt.total_return > 0).sum())} of {len(yt)} years positive, "
                f"median {rep.median_cal_year_return:+.2%}", fontsize=10.5)
ax[1].tick_params(axis="x", rotation=60, labelsize=7)

fig.suptitle(f"Sharpe {rep.sharpe:.2f} (CI {rep.sharpe_ci_low:.2f} to {rep.sharpe_ci_high:.2f}), "
             f"PSR {rep.psr:.2f}, and it needs {rep.min_trl / 504:.0f} yrs of data to prove SR>0",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 7, "metrics")
