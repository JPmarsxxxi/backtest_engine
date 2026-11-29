# =================================================================================================
# x048 CELL 2 — VWAP CONSTRUCTION SANITY CHECK (extends C1)
#
# Builds both VWAP variants at one representative mid-grid window (4h formation) and checks they
# construct cleanly before the full formation x hold grid (Cell 3). Reuses `df` from Cell 1 —
# persistent kernel, no reload.
#
# ROLLING VWAP: trailing N-bar window, no reset -> the economically cleaner version (no
# lens.md "clock as state variable" issue).
# SESSION VWAP: resets at 00:00 UTC each day, cumulative within the session -> included because the
# user asked for both, flagged going in as the weaker economic story in a 24/7 market.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

FORM_BARS_4H = 48  # 4h at 5m bars, the sanity-check reference window

pv = df["close"] * df["volume"]

# rolling VWAP (trailing 4h, no reset)
roll_vwap = pv.rolling(FORM_BARS_4H).sum() / df["volume"].rolling(FORM_BARS_4H).sum()

# session-anchored VWAP (resets 00:00 UTC)
day = df.index.date
sess_pv_cum = pv.groupby(day).cumsum()
sess_vol_cum = df["volume"].groupby(day).cumsum()
sess_vwap = sess_pv_cum / sess_vol_cum

df["roll_vwap_4h"] = roll_vwap
df["sess_vwap"] = sess_vwap
df["roll_dist"] = (df["close"] - df["roll_vwap_4h"]) / df["close"]
df["sess_dist"] = (df["close"] - df["sess_vwap"]) / df["close"]

print("rolling VWAP: NaN count", df["roll_vwap_4h"].isna().sum(), "(expected = warmup,", FORM_BARS_4H - 1, ")")
print("session VWAP: NaN count", df["sess_vwap"].isna().sum(), "(expected = 0, first bar of each day = own price)")
print("\nroll_dist describe:\n", df["roll_dist"].describe())
print("\nsess_dist describe:\n", df["sess_dist"].describe())

# sample week for visual sanity — pick a week with real movement, not cherry-picked for the effect,
# just for "does the construction look right": 2021-05-10 to 2021-05-17 (May 2021 crash week)
sample = df.loc["2021-05-10":"2021-05-17"]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                     subplot_titles=("Price vs rolling-4h VWAP vs session VWAP (sample week)",
                                      "Distance from each VWAP, % of price"))
x = sample.index.to_pydatetime()
fig.add_trace(go.Scatter(x=x, y=sample["close"], mode="lines", name="close", line=dict(color=GRAY, width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=sample["roll_vwap_4h"], mode="lines", name="rolling VWAP 4h", line=dict(color=PAL[0], width=1.4)), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=sample["sess_vwap"], mode="lines", name="session VWAP", line=dict(color=PAL[3], width=1.4)), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=100 * sample["roll_dist"], mode="lines", name="rolling dist %", line=dict(color=PAL[0], width=1)), row=2, col=1)
fig.add_trace(go.Scatter(x=x, y=100 * sample["sess_dist"], mode="lines", name="session dist %", line=dict(color=PAL[3], width=1)), row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=GRAY, row=2, col=1)
fig.update_layout(title_text="x048 C1(ext) — VWAP construction sanity, sample week 2021-05-10/17", height=620, showlegend=True)
cellplot(fig, 2, "vwap_sanity")
