# =================================================================================================
# x049 CELL 18 — PROP SIZING MATH: what position size fits BOTH FTMO limits (10% overall, 5% daily)?
# =================================================================================================
import numpy as np
import pandas as pd

eq = result_ada.equity_curve
ret = result_ada.returns.fillna(0.0)

# worst single CALENDAR DAY return (not just worst bar) -- resample hourly returns to daily compounded
daily_ret = (1 + ret).resample("1D").prod() - 1
worst_day = daily_ret.min()
worst_day_date = daily_ret.idxmin()
print(f"Worst single calendar day return (at 100% sizing): {worst_day:.2%} on {worst_day_date.date()}")

max_dd = (eq - eq.cummax()).div(eq.cummax()).min()
print(f"Max drawdown (at 100% sizing): {max_dd:.2%}")

FTMO_MAX_DD = 0.10
FTMO_MAX_DAILY = 0.05

scale_from_dd = FTMO_MAX_DD / abs(max_dd)
scale_from_daily = FTMO_MAX_DAILY / abs(worst_day)
binding_scale = min(scale_from_dd, scale_from_daily)

print(f"\nScale implied by overall -10% limit:  {scale_from_dd:.3f}  ({scale_from_dd:.1%} of full notional)")
print(f"Scale implied by daily -5% limit:     {scale_from_daily:.3f}  ({scale_from_daily:.1%} of full notional)")
print(f"BINDING constraint: {'daily loss limit' if scale_from_daily < scale_from_dd else 'overall drawdown limit'}")
print(f"-> position size that fits BOTH: {binding_scale:.1%} of full notional")

scaled_total_return = binding_scale * ((eq.iloc[-1]/eq.iloc[0]) - 1)
years = (eq.index[-1] - eq.index[0]).days / 365.25
print(f"\nAt that size: total return ~ {scaled_total_return:.1%} over {years:.1f}yr "
      f"(~{scaled_total_return/years:.1%}/yr, linear-scaling approximation)")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(["overall -10%\nlimit implies", "daily -5%\nlimit implies"],
       [scale_from_dd * 100, scale_from_daily * 100], color=[PAL[0], PAL[3]])
ax.axhline(binding_scale * 100, color=GRAY, ls="--")
ax.annotate(f"binding: {binding_scale:.1%}", xy=(0.5, binding_scale * 100), color=GRAY, ha="center", va="bottom")
ax.set_ylabel("% of full notional")
ax.set_title("x049 ADA-only — position size implied by each FTMO limit")
fig.tight_layout()
cellplot(fig, 18, "prop_sizing")
