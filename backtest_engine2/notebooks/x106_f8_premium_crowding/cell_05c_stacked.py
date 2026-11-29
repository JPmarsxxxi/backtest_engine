# Cell 5c — Stacked turnover controls (D35): ema-smoothed f004 AND a slower rebalance clock, one book each.
# D36 grid: ema λ {0.05, 0.02} x every {24h, 168h} = 4 trials, K_cum_train 1,439 -> 1,443. Pick rule D29 over all 16.
GRID5C = {f"ema_{lam}+every_{n}h": (F8StrategyTC(every=n, label=f"ema lam={lam} + every {n}h"), EMA[lam])
          for lam in (0.05, 0.02) for n in (24, 168)}
R5C = {}
for name, (strat, f) in GRID5C.items():
    t0 = time.time()
    R5C[name] = Engine(build_panel(f), strat, costs=costs, liquidity=None, initial_capital=CAPITAL).run(start=g2[0])
    print(f"ran {name}: {repr(strat)}  [{time.time() - t0:.0f}s]")

for name, r in R5C.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    diff = (r.gross_pnl - (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max()
    assert tr_held == 0 and diff < 1e-4, (name, tr_held, diff)
print("\nchecks: $0 traded on closed/stale coin-bars, engine gross == hand mid-to-mid — all 4 runs")


def stats(r):
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    netw = r.positions.shift(1).sum(axis=1) / eq0
    reb = int((r.trades.abs().sum(axis=1) > 0).sum())
    return {"gross bp/h": g_ret.mean() * 1e4, "of which market": (netw * mkt).iloc[1:].mean() * 1e4,
            "cost bp/h": (r.costs / eq0).iloc[1:].mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
            "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
            "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
            "turnover x/day": (r.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
            "bars traded": reb, "final equity $": r.equity_curve.iloc[-1]}


T5C = pd.DataFrame({n: stats(r) for n, r in R5C.items()}).T
print("\nTRAIN 2022-04-01 -> 2023-03-20, rank book, $100k, costs on, no cap — stacked controls:")
print(T5C.round(3).to_string())
print("\nfor reference, the single controls they are built from (Cell 5b):")
print(num.loc[["ema_0.05", "ema_0.02", "every_24h", "every_168h"],
              ["gross bp/h", "cost bp/h", "net bp/h", "net Sharpe", "gross t", "turnover x/day"]].round(3).to_string())

ALL16 = pd.concat([num[["gross bp/h", "cost bp/h", "net bp/h", "net Sharpe", "gross t", "turnover x/day"]],
                   T5C[["gross bp/h", "cost bp/h", "net bp/h", "net Sharpe", "gross t", "turnover x/day"]]])
best = ALL16["net Sharpe"].max()
tied = ALL16[ALL16["net Sharpe"] >= best - 0.1].sort_values("turnover x/day")
FROZEN5C = tied.index[0]
print(f"\nPICK (D29 rule over all 16): {FROZEN5C} | net Sharpe {ALL16.loc[FROZEN5C, 'net Sharpe']:.2f}, net "
      f"{ALL16.loc[FROZEN5C, 'net bp/h']:+.3f} bp/h, gross {ALL16.loc[FROZEN5C, 'gross bp/h']:+.3f} "
      f"(t {ALL16.loc[FROZEN5C, 'gross t']:.2f}), turnover {ALL16.loc[FROZEN5C, 'turnover x/day']:.2f}x/day"
      + (f" | ties within 0.1: {list(tied.index)}" if len(tied) > 1 else ""))
print("K_cum_train after this cell: 1,443")

import plotly.graph_objects as go
fig = go.Figure()
for i, (name, r) in enumerate(R5C.items()):                      # <= 4 series (dataviz rule)
    fig.add_trace(go.Scatter(x=r.equity_curve.index, y=r.equity_curve, name=name, line=dict(width=1.8, color=PAL[i])))
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"Net equity of the 4 stacked books from $100k; best of all 16 settings: {FROZEN5C} "
                        f"{ALL16.loc[FROZEN5C, 'net bp/h']:+.2f} bp/h",
                  yaxis_title="equity, $", legend=dict(orientation="h", y=1.12))
cellplot(fig, 5, "stacked_equity")
