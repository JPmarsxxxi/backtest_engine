# =================================================================================================
# x049 CELL 14 — MAX DRAWDOWN CHECK (the practical FTMO-viability question, separate from edge/cost)
# =================================================================================================
import numpy as np
import pandas as pd

eq = result.equity_curve
running_peak = eq.cummax()
dd = (eq - running_peak) / running_peak
max_dd = dd.min()
max_dd_date = dd.idxmin()
peak_date = eq.loc[:max_dd_date].idxmax()

print(f"Max drawdown: {max_dd:.2%}  at {max_dd_date}  (peak was {eq.loc[peak_date]:,.0f} on {peak_date})")
print(f"FTMO's typical max-drawdown limit is ~10% -- this would have breached it at "
      f"{dd[dd <= -0.10].index[0] if (dd <= -0.10).any() else 'never'}")

# how many separate times did drawdown breach -10%, -20%, -30%, -50%?
for lvl in [0.10, 0.20, 0.30, 0.50]:
    breach = dd <= -lvl
    print(f"  breached -{int(lvl*100)}%: {'YES' if breach.any() else 'no'}"
          + (f", first at {dd[breach].index[0]}" if breach.any() else ""))

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(figsize=(13, 3.2))
ax.fill_between(dd.index, dd.values * 100, 0, color=PAL[7], alpha=0.6)
ax.axhline(-10, color=GRAY, ls="--", lw=1.2)
ax.annotate("FTMO -10% limit", xy=(dd.index[100], -10), color=GRAY, fontsize=9, va="bottom")
ax.set_ylabel("drawdown %")
ax.set_title(f"x049 — drawdown profile, max {max_dd:.1%} on {max_dd_date.date()}")
fig.tight_layout()
cellplot(fig, 14, "drawdown")
