# Cell 5 — Costs + liquidity  (PROTOCOL section 6: mandatory BEFORE any Engine.run)
# Stage 3 • skill: skills/04-costs.md
#
# Cost basis, per your decisions:
#   Spread       spec's c_*_bps charged PER SIDE as half_bps -> a round trip costs 2x.
#   Commission   none separately: the paper's per-contract bps are read as all-in.
#   ShortBorrow  ZERO. These are futures; a short costs margin, not stock borrow. The spec's
#                structural flag "short exposure but no borrow cost modelled" was written from an
#                equity template and does not apply. Margin interest is a separate cost the
#                engine does not model at all (skills/04-costs.md section 10) — recorded, not charged.
#   MarketImpact omitted: ADV is $2.5-22.7B/leg against a $1M book, so ratio ~4e-5 and sqrt impact
#                would be ~0.06 bps at k=10 — numerically irrelevant, and the spec never mentions it.

from backtest.costs import CompositeCostModel, Spread, LiquidityCap    # noqa: E402

CAP_PCT = 0.10
ADV_LOOKBACK = 20

costs = CompositeCostModel([Spread(half_bps=HALF_BPS)])
liq = LiquidityCap(cap_pct=CAP_PCT, adv_lookback=ADV_LOOKBACK)

print("Cost components:", [type(m).__name__ for m in costs.models])
print(f"  Spread half_bps (per side): {HALF_BPS}")
print(f"  Commission: none (spec's c_*_bps read as all-in)")
print(f"  ShortBorrow: none (futures - margin, not borrow; recorded as an unmodelled cost)")
print(f"  MarketImpact: none (spec silent; impact ~0.06 bps at this ADV/book ratio)")
print(f"LiquidityCap: cap_pct={liq.cap_pct}, adv_lookback={liq.adv_lookback}")
print(f"Panel has volume: {panel.has_field('volume')}   fields {panel.available_fields()}")
assert panel.has_field("volume"), "LiquidityCap requires volume — Stage 1 must supply it"

# ---------------------------------------------------------------- what will this actually cost?
CAPITAL = 1_000_000.0
w_typ = W[W.abs().sum(axis=1) > 1e-12].abs().mean()          # mean |weight| per leg in a position
notional = w_typ * CAPITAL
bps_paid = pd.Series(HALF_BPS)[notional.index]
one_way = float((notional * bps_paid / 1e4).sum())
print(f"\nrepresentative FULL position on ${CAPITAL:,.0f}:")
for a in ASSETS:
    print(f"  {a:24s} |w| {w_typ[a]:.4f} -> ${notional[a]:>10,.0f} @ {bps_paid[a]:6.2f} bps "
          f"= ${notional[a] * bps_paid[a] / 1e4:>8,.2f}")
print(f"  open (one way)  ${one_way:,.2f} = {one_way / CAPITAL * 1e4:.2f} bps of capital")
print(f"  round trip      ${2 * one_way:,.2f} = {2 * one_way / CAPITAL * 1e4:.2f} bps of capital")

n_trades = cell4["n_entries"]
gross_annual_cost = 2 * one_way * n_trades / (len(oos_dates) / 252)
print(f"\n{n_trades} round trips over {len(oos_dates) / 252:.2f} years")
print(f"  -> ~${gross_annual_cost:,.0f}/yr = {gross_annual_cost / CAPITAL:.2%} of capital per year")
print(f"  the strategy must clear this before any profit. Median holding period is "
      f"{cell4['holding_bars']['median']:.0f} bar(s).")

# liquidity: will the cap ever bind?
adv_med = (volume.tail(ADV_LOOKBACK).median() * prices.iloc[-1])
cap_dollars = CAP_PCT * adv_med
max_trade = 2 * notional              # a direction flip trades twice the position
print(f"\nliquidity headroom (cap = {CAP_PCT:.0%} of ADV notional):")
for a in ASSETS:
    print(f"  {a:24s} cap ${cap_dollars[a] / 1e6:>10,.1f}M  vs max trade "
          f"${max_trade[a] / 1e6:.3f}M  -> binds: {bool(max_trade[a] > cap_dollars[a])}")

cell5 = {
    "components": [type(m).__name__ for m in costs.models],
    "spread_half_bps_per_side": HALF_BPS,
    "commission": None, "short_borrow": None, "market_impact": None,
    "unmodelled_costs": ["futures margin interest (engine has no margin model)",
                         "roll cost of the continuous series (embedded in the price data)"],
    "cap_pct": CAP_PCT, "adv_lookback": ADV_LOOKBACK,
    "one_way_cost_bps_of_capital": one_way / CAPITAL * 1e4,
    "round_trip_cost_bps_of_capital": 2 * one_way / CAPITAL * 1e4,
    "est_annual_cost_pct": gross_annual_cost / CAPITAL,
    "cap_binds_any_leg": bool((max_trade > cap_dollars).any()),
}
Path("cell5_meta.json").write_text(json.dumps(cell5, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- plot
lab = [a.replace("SHANGHAI_CRUDE_FUTURES", "SHANGHAI") for a in ASSETS]
fig = go.Figure()
fig.add_trace(go.Bar(x=lab, y=[notional[a] * bps_paid[a] / 1e4 for a in ASSETS],
                     name="cost per side ($)", marker_color=PAL[0],
                     text=[f"{bps_paid[a]:.1f} bps" for a in ASSETS], textposition="outside"))
fig.add_hline(y=one_way / 3, line=dict(color=GRAY, width=1, dash="dot"))
fig.add_annotation(x=lab[0], y=one_way / 3, text="  equal-split reference", showarrow=False,
                   xanchor="left", yshift=9, font=dict(color=GRAY, size=10))
fig.update_layout(
    title=f"Shanghai's 53.7 bps dominates: one round trip costs "
          f"{2 * one_way / CAPITAL * 1e4:.0f} bps of capital, ~{gross_annual_cost / CAPITAL:.0%}/yr "
          f"over {n_trades} trades",
    yaxis_title="cost per side on a 1M USD book (USD)", showlegend=False, margin=dict(t=100))
cellplot(fig, 5, "cost_budget")

pd.DataFrame({"|w|": w_typ.round(4), "notional": notional.round(0),
              "half_bps": bps_paid, "cost_per_side": (notional * bps_paid / 1e4).round(2)})
