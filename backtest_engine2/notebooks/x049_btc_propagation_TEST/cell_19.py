# =================================================================================================
# x049 CELL 19 — STAGE 7: REAL MetricsReport for BOTH the basket and ADA-only runs
#
# Never actually run before -- prior cells used ad hoc prints, not the engine's own metrics module.
# ann_factor must be HOURLY bars/year (24*365.25), not the 252-daily default.
# =================================================================================================
from backtest.metrics import compute_metrics
import pandas as pd

ANN_FACTOR_H = 24 * 365.25

rep_basket = compute_metrics(result.returns, result.equity_curve, costs=result.costs,
                              trades=result.trades, ann_factor=ANN_FACTOR_H)
rep_ada = compute_metrics(result_ada.returns, result_ada.equity_curve, costs=result_ada.costs,
                           trades=result_ada.trades, ann_factor=ANN_FACTOR_H)

fields = ["total_return", "ann_return", "ann_vol", "sharpe", "sharpe_ci_low", "sharpe_ci_high",
          "sortino", "calmar", "psr", "min_trl", "max_drawdown", "time_under_water",
          "hit_rate", "turnover", "margin", "var_5", "cvar_5", "total_pnl", "total_costs", "gross_pnl"]

rows = {}
for f in fields:
    rows[f] = {"basket (DOGE/ADA/XRP)": getattr(rep_basket, f), "ADA-only": getattr(rep_ada, f)}
comp = pd.DataFrame(rows).T
print(comp.to_string())

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(["basket\nSharpe", "ADA-only\nSharpe", "basket\nCalmar", "ADA-only\nCalmar"],
       [rep_basket.sharpe, rep_ada.sharpe, rep_basket.calmar, rep_ada.calmar],
       color=[PAL[0], PAL[1], PAL[0], PAL[1]])
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_title("x049 Stage 7 — real MetricsReport: Sharpe & Calmar, basket vs ADA-only")
fig.tight_layout()
cellplot(fig, 19, "metrics_report_compare")
