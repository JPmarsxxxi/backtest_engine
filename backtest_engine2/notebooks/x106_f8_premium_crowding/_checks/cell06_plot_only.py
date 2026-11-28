import plotly.graph_objects as go
g_eq = CAPITAL * (1 + g_ret).cumprod()
fig = go.Figure([go.Scatter(x=g_eq.index, y=g_eq, name="gross", line=dict(color=PAL[0], width=1.6)),
                 go.Scatter(x=rv.equity_curve.index, y=rv.equity_curve, name="net",
                            line=dict(color=PAL[0], width=1.6, dash="dot"))])
for t in reb:
    fig.add_vline(x=t.isoformat(), line=dict(color="#e6e5e0", width=1))
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"VAL (one shot): frozen weekly F8 book, net {VAL['net bp/h']:+.2f} bp/h, gross t "
                        f"{VAL['gross t']:.2f} -> {VERDICT}", yaxis_title="equity, $",
                  legend=dict(orientation="h", y=1.1))
cellplot(fig, 6, "val_equity")
