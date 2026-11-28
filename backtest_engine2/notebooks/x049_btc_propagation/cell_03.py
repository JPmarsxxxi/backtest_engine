# =================================================================================================
# x049 CELL 3 — ZOOM: post-event only (the pre-event window was a trough-anchoring artifact, not signal)
#
# Two views: (a) each coin's own post-event path, own color scale; (b) each coin's path RELATIVE TO
# BTC's own bounce at the same horizon (over/under-reaction vs the asset that actually had the event).

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY, DIV

post_mask = offsets >= 0
post_offsets = offsets[post_mask]
post_df = avg_df.loc[post_offsets]

order_post = post_df.loc[POST].sort_values().index.tolist()

btc_path = post_df["BTCUSDT"]
relative_df = post_df.subtract(btc_path, axis=0)  # each coin minus BTC's own bounce, in bp

print("Post-event average cumulative return (bp), relative to BTC's own bounce, at key horizons:")
for h in [1, 4, 12, 24, 48]:
    row = relative_df.loc[h].sort_values()
    print(f"  h=+{h:2d}h:  weakest-vs-BTC {row.index[0]}={row.iloc[0]:+.1f}bp   "
          f"strongest-vs-BTC {row.index[-1]}={row.iloc[-1]:+.1f}bp")

fig = make_subplots(rows=1, cols=2, subplot_titles=("Post-event path, own scale (bp)",
                                                       "Post-event path MINUS BTC's own path (bp)"))
fig.add_trace(go.Heatmap(z=post_df[order_post].values.T, x=post_offsets, y=order_post,
                          colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]], zmid=0,
                          colorbar=dict(title="bp", x=0.46)), row=1, col=1)
order_rel = relative_df.loc[POST].sort_values().index.tolist()
fig.add_trace(go.Heatmap(z=relative_df[order_rel].values.T, x=post_offsets, y=order_rel,
                          colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]], zmid=0,
                          colorbar=dict(title="bp vs BTC")), row=1, col=2)
fig.update_layout(title_text=f"x049 — post-event only (n={len(anchor_pos):,}): absolute vs relative-to-BTC",
                   height=560)
cellplot(fig, 3, "post_event_zoom")
