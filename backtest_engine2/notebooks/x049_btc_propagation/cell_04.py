# =================================================================================================
# x049 CELL 4 — PLACEBO CONTROL: is DOGE/MATIC's big post-event number just their own 2021 drift?
#
# For each real event, draw a RANDOM hour from the same +-20-day window (same calendar period, same
# volatility regime -- but NOT tied to BTC's actual dip). Repeat 20x to smooth the null. If the
# placebo shows the same big DOGE/MATIC numbers, that confirms it's ambient drift, not a reaction.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY, DIV

rng = np.random.default_rng(42)
WINDOW_DAYS = 20
WINDOW_H = WINDOW_DAYS * 24
N_REPS = 20

n_hours = len(idx)
real_anchor = anchor_pos  # from Cell 2, already edge-filtered, 425 events

null_paths = np.empty((N_REPS, len(offsets), len(coins)))
for rep in range(N_REPS):
    lo = np.clip(real_anchor - WINDOW_H, PRE, n_hours - POST - 1)
    hi = np.clip(real_anchor + WINDOW_H, PRE, n_hours - POST - 1)
    placebo_pos = rng.integers(lo, hi + 1)
    anchor_px_p = vals[placebo_pos, :]
    mat = np.empty((len(placebo_pos), len(offsets), len(coins)))
    for j, off in enumerate(offsets):
        mat[:, j, :] = vals[placebo_pos + off, :] / anchor_px_p - 1.0
    null_paths[rep] = np.nanmean(mat, axis=0) * 1e4

null_avg = null_paths.mean(axis=0)  # (n_offsets, n_coins)
null_df = pd.DataFrame(null_avg, index=offsets, columns=coins)

post_offsets_local = offsets[offsets >= 0]
real_post = avg_df.loc[post_offsets_local]
null_post = null_df.loc[post_offsets_local]

print(f"REAL vs PLACEBO, average cumulative return (bp) at h=+48h:")
comp = pd.DataFrame({"real": real_post.loc[POST], "placebo": null_post.loc[POST]})
comp["real_minus_placebo"] = comp["real"] - comp["placebo"]
print(comp.sort_values("real_minus_placebo").round(1).to_string())

fig = go.Figure()
for coin, color in [("DOGEUSDT", PAL[7]), ("MATICUSDT", PAL[3]), ("BTCUSDT", PAL[0]), ("LTCUSDT", GRAY)]:
    fig.add_trace(go.Scatter(x=post_offsets_local, y=real_post[coin], mode="lines",
                              name=f"{coin} REAL", line=dict(color=color, width=2)))
    fig.add_trace(go.Scatter(x=post_offsets_local, y=null_post[coin], mode="lines",
                              name=f"{coin} placebo", line=dict(color=color, width=1.4, dash="dot")))
fig.add_hline(y=0, line_dash="dash", line_color=GRAY)
fig.update_layout(title_text="x049 — real event-anchored path vs placebo (same calendar window, random hour)",
                   xaxis_title="hours after event", yaxis_title="avg cumulative return (bp)", height=480)
cellplot(fig, 4, "placebo_control")
