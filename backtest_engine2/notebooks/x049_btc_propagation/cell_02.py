# =================================================================================================
# x049 CELL 2 — EVENT-STUDY MATRIX: what does every coin do around a BTC extreme-dislocation moment?
#
# Anchor each of the 427 BTC events to its floor hourly bar. For each coin, extract cumulative
# return relative to the anchor bar across a -8h to +48h window, average across all 427 events.
# Pure observation -- no claim about shape yet.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY, DIV

PRE, POST = 8, 48  # hours before / after the anchor
offsets = np.arange(-PRE, POST + 1)

vals = wide.values  # (n_hours, n_coins)
idx = wide.index
coins = list(wide.columns)

# snap each event to its floor hourly bar (last hourly bar <= event time)
anchor_pos = idx.searchsorted(event_times, side="right") - 1
valid = (anchor_pos - PRE >= 0) & (anchor_pos + POST < len(idx))
anchor_pos = anchor_pos[valid]
print(f"Events usable after window-edge filter: {len(anchor_pos):,} / {len(event_times):,}")

# (n_events, n_offsets, n_coins) cumulative return relative to each event's anchor price
anchor_px = vals[anchor_pos, :]  # (n_events, n_coins)
event_matrix = np.empty((len(anchor_pos), len(offsets), len(coins)))
for j, off in enumerate(offsets):
    event_matrix[:, j, :] = vals[anchor_pos + off, :] / anchor_px - 1.0

avg_path = np.nanmean(event_matrix, axis=0) * 1e4  # (n_offsets, n_coins), in bp
avg_df = pd.DataFrame(avg_path, index=offsets, columns=coins)

print("\nAverage cumulative return (bp) vs the anchor bar, at a few key horizons:")
for h in [-4, -1, 0, 1, 4, 12, 24, 48]:
    if h in avg_df.index:
        row = avg_df.loc[h].sort_values()
        print(f"  h={h:+3d}h:  min {row.index[0]}={row.iloc[0]:+.1f}bp   "
              f"max {row.index[-1]}={row.iloc[-1]:+.1f}bp   BTCUSDT={avg_df.loc[h,'BTCUSDT']:+.1f}bp")

# sort coins by their h=+48 average for a readable heatmap
order = avg_df.loc[POST].sort_values().index.tolist()

fig = go.Figure(go.Heatmap(
    z=avg_df[order].values.T, x=offsets, y=order,
    colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]],
    zmid=0, colorbar=dict(title="avg cum.<br>return (bp)"),
))
fig.add_vline(x=0, line_dash="dash", line_color=GRAY)
fig.update_layout(title_text=f"x049 — average cumulative return around BTC extreme-dislocation events "
                              f"(n={len(anchor_pos):,}), by coin x hours-since-event",
                   xaxis_title="hours relative to event", yaxis_title="coin", height=560)
cellplot(fig, 2, "event_study_heatmap")
