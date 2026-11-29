# =================================================================================================
# x049 CELL 12 — ENGINE STAGE 3: COSTS + LIQUIDITY
#
# Real FTMO costs, data/ftmo_crypto_cost_menu.parquet:
#   commission  3.25bp/side (2 trade events -> 6.5bp RT), flat across assets
#   spread      PER-ASSET dict, half of each coin's real FULL spread (menu convention, same as #048):
#               DOGEUSD 11.02/2=5.51 | ADAUSD 15.11/2=7.55 | XRPUSD 11.12/2=5.56
#   swap        -30%/yr both directions (FTMO standard crypto swap), continuous-accrual approximation
#               -- MATTERS MORE HERE than in #048: a 48h hold crosses at least one real rollover for
#               certain, not a ~17% chance. trading_days = hourly bars/year (24*365.25).
# No MarketImpact/LiquidityCap -- no volume needed at this position scale, matches #048 precedent.

from backtest.costs import Commission, Spread, Swap, CompositeCostModel

BARS_PER_YEAR_H = 24 * 365.25

costs = CompositeCostModel([
    Commission(bps=3.25),
    Spread(half_bps={"DOGEUSD": 11.02 / 2, "ADAUSD": 15.11 / 2, "XRPUSD": 11.12 / 2}),
    Swap(swap_long=-30.0, swap_short=-30.0, trading_days=BARS_PER_YEAR_H),
])
liq = None

print("Cost components:", [type(m).__name__ for m in costs.models])
print(f"Panel has volume: {panel.has_field('volume')}")

# sanity: round-trip cost per asset on a $10,000 notional trade
import pandas as pd
notional = 10_000.0
class _FakeView:
    prices = prices.iloc[-50:]
for a in ASSETS:
    entry = pd.Series({a: notional})
    exit_ = pd.Series({a: -notional})
    rt = costs.trade_cost(entry, _FakeView()) + costs.trade_cost(exit_, _FakeView())
    print(f"  {a}: round-trip (comm+spread) = {rt/notional*1e4:.3f} bp")

# swap sanity: 48h continuous accrual on $10,000
pos = pd.Series({a: notional for a in ASSETS})
one_bar_swap = costs.models[2].holding_cost(pos, _FakeView())
swap_48h_bp = one_bar_swap * 48 / (notional * len(ASSETS)) * 1e4
print(f"\nSwap, 48h continuous accrual, per asset: {swap_48h_bp:.3f} bp "
      f"(expect ~{30.0/365.25*2:.3f}bp = 2 days worth of 30%/yr)")

total_rt_48h = None
import numpy as np
rts = []
for a in ASSETS:
    entry = pd.Series({a: notional}); exit_ = pd.Series({a: -notional})
    rt = (costs.trade_cost(entry, _FakeView()) + costs.trade_cost(exit_, _FakeView())) / notional * 1e4
    rts.append(rt + swap_48h_bp)
print(f"\nTotal expected round-trip cost per asset (comm+spread+swap, 48h hold): "
      f"{dict(zip(ASSETS, [round(x,2) for x in rts]))}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(ASSETS, rts, color=PAL[:3])
ax.set_ylabel("round-trip bp (comm+spread+swap, 48h)")
ax.set_title("x049 Stage 3 — real FTMO cost stack per asset, 48h hold")
fig.tight_layout()
cellplot(fig, 12, "cost_stack")
