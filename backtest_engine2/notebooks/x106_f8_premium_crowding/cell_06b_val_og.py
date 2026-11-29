# Cell 6b — VAL check of the ORIGINAL hourly spec (D47/D48): rank book re-ranked every hour, same-bar, holds through
# closures / stale quotes, costs on, no cap. VAL data = cell 6's (already built and audited). Pass rule D40. K_val -> 2.
og = F8StrategyV3("rank")
rv_og = Engine(panel_v, og, costs=costs_v, liquidity=None, initial_capital=CAPITAL).run(start=gv[0])
print(f"ran OG on VAL: {repr(og)}")
assert int((rv_og.trades.abs().where(closedv | stalev) > 1e-6).sum().sum()) == 0
assert (rv_og.gross_pnl - (rv_og.positions.shift(1) * (pxv / pxv.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max() < 1e-4
eq0 = rv_og.equity_curve.shift(1)
g_ret, n_ret = (rv_og.gross_pnl / eq0).iloc[1:], rv_og.returns.iloc[1:]
VAL_OG = {"gross bp/h": g_ret.mean() * 1e4,
          "of which market": ((rv_og.positions.shift(1).sum(axis=1) / eq0) * mktv).iloc[1:].mean() * 1e4,
          "cost bp/h": (rv_og.costs / eq0).iloc[1:].mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
          "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
          "net t": n_ret.mean() / n_ret.std() * np.sqrt(len(n_ret)),
          "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
          "gross Sharpe": g_ret.mean() / g_ret.std() * np.sqrt(HPY),
          "turnover x/day": (rv_og.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
          "final equity $": rv_og.equity_curve.iloc[-1]}
print("\nVAL 2023-03-25 -> 2023-11-30, ORIGINAL hourly spec, $100k, costs on, no cap:")
for k, v in VAL_OG.items():
    print(f"  {k:16s} {v:+14.3f}")
if VAL_OG["net bp/h"] > 0 and VAL_OG["gross t"] >= 1.96:
    VERDICT_OG = "SUPPORTED"
elif VAL_OG["net bp/h"] < 0 and VAL_OG["net t"] <= -1.65:
    VERDICT_OG = "REFUTED"
else:
    VERDICT_OG = "INCONCLUSIVE"
print(f"\nVAL VERDICT (D40), original hourly spec: {VERDICT_OG} | K_val (x106) = 2")
print(f"gross edge on VAL {VAL_OG['gross bp/h']:+.3f} bp/h (t {VAL_OG['gross t']:.2f}) vs TRAIN hourly (Cell 4 rank_d0, capped) +0.708 (t 2.89)")

import plotly.graph_objects as go
g_eq = CAPITAL * (1 + g_ret).cumprod()
fig = go.Figure([go.Scatter(x=g_eq.index, y=g_eq, name="gross", line=dict(color=PAL[0], width=1.6)),
                 go.Scatter(x=rv_og.equity_curve.index, y=rv_og.equity_curve, name="net", line=dict(color=PAL[0], width=1.6, dash="dot"))])
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"VAL, original hourly F8: gross {VAL_OG['gross bp/h']:+.2f} bp/h (t {VAL_OG['gross t']:.1f}), "
                        f"net {VAL_OG['net bp/h']:+.1f} bp/h -> {VERDICT_OG}", yaxis_title="equity, $ (log)", yaxis_type="log",
                  legend=dict(orientation="h", y=1.1))
cellplot(fig, 6, "val_og_equity")
