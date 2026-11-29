# Cell 12 — Stage 8: Monte Carlo nulls (skills/10-simulation.md §6.1), on mc_generators.MonteCarloEngine.
# Ported 2026-11-21 (SPEC_ENGINE Part D): the old backtest.simulation package (fit-your-own generators, the
# stylized-fact validator, a strategy run per synthetic path) was removed. Now:
#   - which generators may serve as a null on these returns is decided by mc_generators.selection from the
#     known-answer record, fitted on the real OOS GC returns (2015 -> 2025-10) - not chosen by hand;
#   - each null is refitted walk forward on the data before each 1-year block and asked: how often does the real
#     vol_only book earn as much on returns that have no edge? (fixed-signal null: the real positions stay, the
#     returns are redrawn; one p-value per null and block, never combined);
#   - the recomputed-signal null is not run: the strategy reads high/low and its own trade state, not the close alone;
#   - tail realism: do each null's generated returns have the real data's tails? (reported, never hidden).
# Costs are excluded: the null tests the signal, not the venue.
import mc_generators.selection as SEL
from mc_generators import MonteCarloEngine

# 1. The real vol_only book on the OOS dates (pre-fit on real 2005-2014, as before).
proto = ForecastToFillGoldStrategy(max_position=P["w_max"], max_gross=P["w_max"], max_net=P["w_max"], vol_only=True)
proto.fit(panel.as_of(pd.Timestamp("2014-12-31")))
real = Engine(panel, proto, costs=Commission(bps=LEG_BPS), initial_capital=1_000_000).run(
    start=eval_dates[0], end=eval_dates[-1])
W = real.weights                                       # fraction of equity held at each bar
print(f"Prototype fit: lam={proto._lam:.3f}; time in market {(W[ASSET].abs() > 0).mean():.1%}")

# 2. The rows the nulls redraw (log returns, missing prices cut) and the frozen selection.
r_log, dates = MonteCarloEngine.train_returns(prices[[ASSET]].loc[eval_dates])
td = SEL.train_data(r_log.to_numpy(), dates=dates, learning_window=[dates[0][:10], dates[-1][:10]],
                    sealed_dates=[], kind="price_path", signal=W.reindex(r_log.index).fillna(0.0).to_numpy(),
                    hold_rows=P["max_age"], nw_lag=P["max_age"])
selection = SEL.select(td, master_seed=0)
print(f"Eligible nulls: {sorted(selection['nulls'])}; dropped: "
      f"{ {k: v['reason'][:60] for k, v in selection['dropped'].items()} }")
mce = MonteCarloEngine(selection, workers=4)

# 3. Every eligible null on every 1-year block (first 2 years fit only), K = 1 here (the cell-10 DSR counts trials).
out = mce.price_nulls(r_log, {"vol_only": W}, block="1Y", fit_only="2Y", k_cum=1, bars_per_year=252)
out["realism"] = mce.realism(r_log, draws=50, block_length=21, stretches=8)
for name, t in mce.tables(out).items():
    print(name)
    print(t.to_string(index=False))
print(mce.report_md({**out, "no_null": selection["no_null"]}))
