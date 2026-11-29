# Cell 6 — Single-path engine run, costs ON
# Stage 4 • skill: skills/05-engine-single-path.md
# fit() once at the train cutoff, trade OOS only. No metrics here — that is Stage 7 (Cell 7).

from backtest.engine import Engine                       # noqa: E402
from data_hygiene import gross_tripwire                  # noqa: E402

strat_run = KLVolterraOilStrategy(
    t_B=T_B, numeraire=NUMERAIRE, var_lags=P["var_lags"], bandwidth_alpha=P["bandwidth_alpha"],
    m=P["m"], n_states=P["N"], ols_init_points=P["ols_init_points"],
    pi_11_init=P["pi_11_init"], pi_22_init=P["pi_22_init"], decay=DECAY,
    T_years=P["T"], r_annual=P["r"], n_volterra=P["N_volterra"],
    bars_per_year=BARS_PER_YEAR, regime_rule=REGIME_RULE, use_ou_exit=True)

engine = Engine(panel, strat_run, costs=costs, liquidity=liq, initial_capital=CAPITAL)
t0 = time.time()
result = engine.run(start=T_B, train_dates=train_dates)
print(f"engine run in {time.time() - t0:.1f}s\n")

md = result.metadata
eq = result.equity_curve
print(f"Bars:                 {len(eq)}   (OOS bars {len(oos_dates)})")
print(f"Rebalances:           {md['n_rebalances']}")
print(f"Date range:           {md['start'].date()} -> {md['end'].date()}")
print(f"fit_called:           {md['fit_called']}")
print(f"Initial:              {md['initial_capital']:>15,.0f} USD")
print(f"Final equity:         {eq.iloc[-1]:>15,.0f} USD")
print(f"Total return:         {(eq.iloc[-1] / md['initial_capital'] - 1):+.2%}")
print(f"Total costs:          {result.costs.sum():>15,.0f} USD "
      f"= {result.costs.sum() / md['initial_capital']:.2%} of initial capital")
print(f"Gross PnL:            {result.gross_pnl.sum():>15,.0f} USD")
print(f"Net PnL:              {result.pnl.sum():>15,.0f} USD")
print(f"Max position weight:  {result.weights.abs().max().max():.2%}  "
      f"(RiskConfig.max_position = {strat_run.risk.max_position})")
print(f"Max gross exposure:   {result.weights.abs().sum(axis=1).max():.2%}  "
      f"(RiskConfig.max_gross = {strat_run.risk.max_gross})")
print(f"Unfilled (liquidity): {result.unfilled.abs().sum().sum():,.2f} USD")

# ---------------------------------------------------------------- maintenance turnover
# Cell 3 predicted the daily re-quoting of lambda-weights would add little turnover because G_t
# drifts with prices in the same direction as the position. Measure it.
lg6 = pd.DataFrame(strat_run.log)
ent6, exi6 = lg6[lg6.event == "entry"], lg6[lg6.event == "exit"]
traded_bars = (result.trades.abs().sum(axis=1) > 1e-9)
event_bars = len(ent6) + len(exi6)
turn_total = result.trades.abs().sum().sum()
print(f"\nturnover decomposition:")
print(f"  bars with any executed trade: {int(traded_bars.sum())}")
print(f"  entry/exit events:            {event_bars}  ({len(ent6)} in, {len(exi6)} out)")
print(f"  maintenance bars:             {int(traded_bars.sum()) - event_bars}")
print(f"  total traded notional:        {turn_total:>15,.0f} USD "
      f"= {turn_total / md['initial_capital']:.1f}x initial capital")
est_rt = 2 * one_way * len(ent6)
print(f"  Cell 5 estimate assumed {len(ent6)} round trips -> {est_rt:,.0f} USD; "
      f"actual costs {result.costs.sum():,.0f} USD "
      f"({result.costs.sum() / est_rt:.2f}x the estimate)")

# ---------------------------------------------------------------- MANDATORY gross tripwire
# PROTOCOL section 6: per-trade gross at true prices, ZERO costs. The helper's ratio form
# (exit/entry - 1) is meaningless for a spread that changes sign, so feed it the algebraically
# identical pair below: it then returns exactly dir * (S_exit - S_entry) / G_entry * 1e4.
print()
S_full = strat_run.js.spread(prices)
G_full = strat_run.js.gross_notional(prices)
pairs = []
for (_, e), (_, x) in zip(ent6.iterrows(), exi6.iterrows()):
    g0 = float(G_full.loc[e["t"]])
    pairs.append((g0, g0 + e["dir"] * (float(S_full.loc[x["t"]]) - float(S_full.loc[e["t"]]))))
if pairs:
    me, mx = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    gross_bp, gross_t, gross_n = gross_tripwire(me, mx, np.ones(len(pairs)),
                                                label="GROSS mid-to-mid (zero-cost), per trade")
    rt_bp = 2 * one_way / CAPITAL * 1e4
    print(f"  round-trip cost is {rt_bp:.2f} bp of capital -> net per trade "
          f"{gross_bp - rt_bp:+.3f} bp")
else:
    gross_bp = gross_t = np.nan
    gross_n = 0

cell6 = {
    "n_bars": int(len(eq)), "n_rebalances": int(md["n_rebalances"]),
    "start": str(md["start"].date()), "end": str(md["end"].date()),
    "fit_called": bool(md["fit_called"]),
    "initial_capital": float(md["initial_capital"]),
    "final_equity": float(eq.iloc[-1]),
    "total_return": float(eq.iloc[-1] / md["initial_capital"] - 1),
    "total_costs": float(result.costs.sum()),
    "gross_pnl": float(result.gross_pnl.sum()), "net_pnl": float(result.pnl.sum()),
    "max_position_weight": float(result.weights.abs().max().max()),
    "max_gross_exposure": float(result.weights.abs().sum(axis=1).max()),
    "unfilled_usd": float(result.unfilled.abs().sum().sum()),
    "bars_with_trades": int(traded_bars.sum()), "entry_exit_events": int(event_bars),
    "total_traded_notional": float(turn_total),
    "gross_tripwire_bp_per_trade": float(gross_bp), "gross_tripwire_t": float(gross_t),
    "gross_tripwire_n": int(gross_n),
    "round_trip_cost_bp": float(2 * one_way / CAPITAL * 1e4),
    "n_entries": int(len(ent6)), "n_exits": int(len(exi6)),
    "exit_reasons": {k: int(v) for k, v in exi6["reason"].value_counts().items()} if len(exi6) else {},
}
Path("cell6_meta.json").write_text(json.dumps(cell6, indent=2), encoding="utf-8")
result.equity_curve.to_frame("equity").to_parquet("cell6_equity.parquet")
result.returns.to_frame("ret").to_parquet("cell6_returns.parquet")
result.weights.to_parquet("cell6_weights.parquet")

# ---------------------------------------------------------------- plot
gross_eq = md["initial_capital"] + result.gross_pnl.cumsum()
fig = go.Figure()
fig.add_trace(go.Scatter(x=eq.index, y=gross_eq.values, name="gross (zero cost)",
                         line=dict(color=GRAY, width=1.4, dash="dash")))
fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="net (costs on)",
                         line=dict(color=PAL[0], width=1.6)))
fig.add_hline(y=md["initial_capital"], line=dict(color=GRAY, width=1, dash="dot"))
fig.update_layout(
    title=f"Net {eq.iloc[-1] / md['initial_capital'] - 1:+.1%} vs gross "
          f"{gross_eq.iloc[-1] / md['initial_capital'] - 1:+.1%}: costs took "
          f"{result.costs.sum() / md['initial_capital']:.0%} of capital over {len(ent6)} trades",
    yaxis_title="equity (USD)",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=100))
cellplot(fig, 6, "equity_gross_vs_net")

result.weights.loc[result.weights.abs().sum(axis=1) > 1e-9].head(3).round(4)
