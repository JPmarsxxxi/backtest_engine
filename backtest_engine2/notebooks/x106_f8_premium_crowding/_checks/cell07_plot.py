import plotly.graph_objects as go
fig = go.Figure()
for i, (k, r) in enumerate(RUNS7.items()):
    eq = r.equity_curve
    fig.add_trace(go.Scatter(x=(eq.index - eq.index[0]).total_seconds() / 86400, y=eq, name=k, line=dict(color=PAL[i], width=1.5)))
fig.add_hline(y=FLOOR, line=dict(color=DIV[2], width=1.2, dash="dash"), annotation_text="FTMO max-loss floor $90k")
dd = T7["days to max-loss breach"]
fig.update_layout(title=f"Equity vs FTMO's $90k floor: every book breaches it; hourly in {dd.iloc[2]:.0f}-{dd.iloc[3]:.0f} days, "
                        f"weekly in {dd.iloc[1]:.0f} (VAL) / {dd.iloc[0]:.0f} (TRAIN) days",
                  xaxis_title="days since start", yaxis_title="equity, $ (log)", yaxis_type="log",
                  legend=dict(orientation="h", y=1.12))
cellplot(fig, 7, "ftmo_rules")
