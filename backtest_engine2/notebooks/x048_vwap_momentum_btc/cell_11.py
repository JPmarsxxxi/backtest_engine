# =================================================================================================
# x048 CELL 11 — ENGINE STAGE 3: COSTS + LIQUIDITY
#
# Real, live-measured FTMO BTCUSD costs (data/ftmo_crypto_cost_menu.parquet, x098_crypto_cost_menu.py):
#   commission   3.25 bp PER SIDE (menu's COMM_RT=6.50 is the round-trip TOTAL) -> Commission(bps=3.25),
#                charged once per trade EVENT (entry, exit separately) by the engine, so 2 events x
#                3.25bp = 6.5bp round trip, matching the menu exactly.
#   spread       menu's spread_bp=0.129 is the FULL bid-ask spread ((ask-bid)/mid), not a half-spread
#                -> Spread(half_bps=0.0645), so 2 trade events x 0.0645 = 0.129bp round trip.
#   swap         -30%/yr BOTH directions (FTMO charges both ways). Real mechanic is a discrete
#                lump-sum at one rollover instant/day; approximated here as CONTINUOUS PRO-RATA
#                accrual (trading_days = bars/year for 5m bars) -- user's call (option a), logged as
#                a methodology TODO (roadmap item 5, alpha_log.md) to build the real rollover-bar
#                detector later. Right on EXPECTATION across many trades, not per-individual-trade.
#   No MarketImpact / LiquidityCap -- both need volume, not on this panel; matches x100_engine_val's
#   precedent (a single fixed-notional CFD has no meaningful ADV constraint at this scale).

from backtest.costs import Commission, Spread, Swap, CompositeCostModel

BARS_PER_YEAR = 288 * 365.25  # 5m bars

costs = CompositeCostModel([
    Commission(bps=3.25),
    Spread(half_bps=0.0645),
    Swap(swap_long=-30.0, swap_short=-30.0, trading_days=BARS_PER_YEAR),
])
liq = None  # no volume on the panel -> LiquidityCap would raise at Engine.__init__

print("Cost components:", [type(m).__name__ for m in costs.models])
print(f"Panel has volume: {panel.has_field('volume')}  (MUST be False here -- confirms no MarketImpact/LiquidityCap risk)")
print(f"LiquidityCap: {liq}")

# sanity: reproduce the menu's 6.5bp commission + 0.129bp spread round-trip on a synthetic $10,000 round trip
import pandas as pd
notional = 10_000.0
fake_view_prices = prices.iloc[-50:]  # reuse the real panel's tail for a plausible view
class _FakeView:
    prices = fake_view_prices
entry_trade = pd.Series({ASSET: notional})
exit_trade = pd.Series({ASSET: -notional})
rt_cost = costs.trade_cost(entry_trade, _FakeView()) + costs.trade_cost(exit_trade, _FakeView())
rt_bp = rt_cost / notional * 1e4
print(f"\nSanity: round-trip cost on a ${notional:,.0f} notional trade = ${rt_cost:.4f} = {rt_bp:.4f} bp")
print(f"  (expect ~{3.25*2 + 0.0645*2:.4f} bp = commission 6.50 + spread 0.129, swap excluded from trade_cost by design)")

# swap sanity: cost of holding $10,000 long for one full day (288 bars) via holding_cost, continuous accrual
pos = pd.Series({ASSET: notional})
one_bar_swap = costs.models[2].holding_cost(pos, _FakeView())
day_swap_bp = one_bar_swap * 288 / notional * 1e4
print(f"\nSwap sanity: holding ${notional:,.0f} long for 288 bars (1 day, continuous accrual) = {day_swap_bp:.4f} bp")
print(f"  (expect ~{30.0/365.25:.4f} bp = 30%/yr / 365.25 days -- one day's worth of a 30%/yr rate)")

swap_4h_bp = one_bar_swap * 48 / notional * 1e4
total_4h_rt_bp = rt_bp + swap_4h_bp
print(f"\nTotal expected round-trip cost for a typical 4h (48-bar) trade: "
      f"{rt_bp:.3f} (comm+spread) + {swap_4h_bp:.3f} (swap, continuous accrual) = {total_4h_rt_bp:.3f} bp")
print(f"For comparison: the stale #011 heuristic used 16.5 bp -- real measured cost is "
      f"{16.5/total_4h_rt_bp:.1f}x smaller.")

fig, ax = plt.subplots(figsize=(8, 4))
labels = ["commission\n(6.50bp)", "spread\n(0.129bp)", "swap, 4h\ncontinuous", "TOTAL\n(real)", "old #011\nheuristic"]
vals = [3.25 * 2, 0.0645 * 2, swap_4h_bp, total_4h_rt_bp, 16.5]
colors = [PAL[0], PAL[0], PAL[0], PAL[3], GRAY]
ax.bar(labels, vals, color=colors)
ax.set_ylabel("round-trip bp")
ax.set_title("Real FTMO BTCUSD cost stack (Stage 3) vs the stale heuristic used in the EDA")
fig.tight_layout()
cellplot(fig, 11, "cost_stack")
