# =================================================================================================
# x049 CELL 15 — PER-EVENT CHECK: does BTC's OWN realized bounce (not just its average) explain the
# altcoin excess? Cell 5 used one static full-sample beta x BTC's AVERAGE excess. This regresses each
# altcoin's per-event return directly on BTC's per-event realized bounce -- a sharper test.

import numpy as np
import pandas as pd
import statsmodels.api as sm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

btc_idx = coins.index("BTCUSDT")
h48 = POST

btc_bounce = vals[real_anchor + h48, btc_idx] / vals[real_anchor, btc_idx] - 1.0  # per-event, real BTC h+48 return

CHECK = ["DOGEUSDT", "ADAUSDT", "XRPUSDT"]
results = {}
fig = make_subplots(rows=1, cols=3, subplot_titles=CHECK)
for i, coin in enumerate(CHECK):
    j = coins.index(coin)
    coin_ret = vals[real_anchor + h48, j] / vals[real_anchor, j] - 1.0
    X = sm.add_constant(btc_bounce * 1e4)  # bp
    y = coin_ret * 1e4
    model = sm.OLS(y, X).fit()
    alpha, event_beta = model.params
    alpha_t, beta_t = model.tvalues
    r2 = model.rsquared
    static_beta = beta_s[coin]
    results[coin] = {"alpha_bp": alpha, "alpha_t": alpha_t, "event_beta": event_beta, "beta_t": beta_t,
                      "static_beta": static_beta, "r2": r2, "n": len(y)}
    fig.add_trace(go.Scatter(x=btc_bounce * 1e4, y=y, mode="markers", marker=dict(size=4, color=PAL[i], opacity=0.5),
                              showlegend=False), row=1, col=i + 1)
    xline = np.array([btc_bounce.min() * 1e4, btc_bounce.max() * 1e4])
    fig.add_trace(go.Scatter(x=xline, y=alpha + event_beta * xline, mode="lines",
                              line=dict(color=PAL[i], width=2), showlegend=False), row=1, col=i + 1)

res_df = pd.DataFrame(results).T
print("Per-event regression: coin_return(h+48) = alpha + event_beta x BTC_return(h+48), n=425 events\n")
print(res_df.round(3).to_string())
print("\nalpha_bp = the excess return NOT explained by BTC's own realized move on that event")
print("alpha_t  = t-stat on alpha (is the unexplained excess significant even controlling for BTC's actual bounce?)")
print("event_beta vs static_beta: is the coin MORE sensitive to BTC specifically during these events?")

fig.update_layout(title_text="x049 — per-event: coin return vs BTC's OWN realized bounce (each dot = one event)",
                   height=420)
cellplot(fig, 15, "per_event_beta")
