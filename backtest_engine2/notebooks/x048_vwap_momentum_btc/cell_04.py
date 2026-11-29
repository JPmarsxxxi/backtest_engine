# =================================================================================================
# x048 CELL 4 — DECAY-FIRST GATE on the reversal region (EDA sub-claim C8)
#
# Era-split IC, NEVER pooled first, on: (a) the diagonal same-timescale reversal cells found in
# Cell 3 (30m/30m .. 1d/1d), (b) the two long-end momentum-flavored cells as contrast.
# Classify each: monotone decay (kill) / flat-or-strongest-recent (survives) / alternating (noise).

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY

WINDOWS = {"30m": 6, "1h": 12, "4h": 48, "8h": 96, "1d": 288, "3d": 864, "7d": 2016}
close = df["close"]
vol = df["volume"]
pv = close * vol

fwd_ret_cache = {hl: close.shift(-hb) / close - 1.0 for hl, hb in WINDOWS.items()}

def roll_dist(fb):
    vwap = pv.rolling(fb).sum() / vol.rolling(fb).sum()
    return (close - vwap) / close

diag_cells = [("30m", "30m"), ("1h", "1h"), ("4h", "4h"), ("8h", "8h"), ("1d", "1d")]
long_cells = [("7d", "3d")]  # rolling formation=7d, hold=3d

day = df.index.date
iso = df.index.isocalendar()
yw = np.array([f"{y}-{w:02d}" for y, w in zip(iso["year"], iso["week"])])
sess_weekly_dist = (close - pv.groupby(yw).cumsum() / vol.groupby(yw).cumsum()) / close

eras = [("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023-Q1", "2023-01-01", "2023-03-19")]

def era_ic_series(dist, fwd):
    out = {}
    for name, start, end in eras:
        pair = pd.concat([dist.loc[start:end], fwd.loc[start:end]], axis=1).dropna()
        pair.columns = ["dist", "fwd"]
        out[name] = pair["dist"].corr(pair["fwd"], method="spearman") if len(pair) > 100 else np.nan
    return out

results = {}
for fl, hl in diag_cells:
    dist = roll_dist(WINDOWS[fl])
    results[f"rolling {fl}/{hl}"] = era_ic_series(dist, fwd_ret_cache[hl])
for fl, hl in long_cells:
    dist = roll_dist(WINDOWS[fl])
    results[f"rolling {fl}/{hl}"] = era_ic_series(dist, fwd_ret_cache[hl])
results["weekly-reset/7d"] = era_ic_series(sess_weekly_dist, fwd_ret_cache["7d"])

era_table = pd.DataFrame(results).T
era_table = era_table[[e[0] for e in eras]]
print("Era-split IC (formation/hold rows x era cols):\n", era_table.round(4).to_string())

def classify(row):
    vals = row.values.astype(float)
    if np.isnan(vals).any():
        return "incomplete"
    signs = np.sign(vals)
    mags = np.abs(vals)
    monotone_decay = all(mags[i] >= mags[i+1] for i in range(len(mags)-1)) and mags[0] > 1.5 * mags[-1]
    all_same_sign = len(set(signs[signs != 0])) <= 1
    strongest_recent = mags[-1] >= mags[0]
    if not all_same_sign:
        return "ALTERNATING (noise)"
    if monotone_decay:
        return "monotone decay (kill)"
    if strongest_recent or (mags.max() - mags.min()) / mags.max() < 0.5:
        return "flat / strongest-recent (survives)"
    return "ambiguous"

print("\nCLASSIFICATION:")
for idx, row in era_table.iterrows():
    print(f"  {idx:>20s}: {classify(row)}")

# plot: one line per cell, era on x-axis
fig = go.Figure()
colors = PAL + [GRAY]
for i, (name, row) in enumerate(era_table.iterrows()):
    fig.add_trace(go.Scatter(x=list(row.index), y=row.values, mode="lines+markers",
                              name=name, line=dict(color=colors[i % len(colors)], width=1.6)))
fig.add_hline(y=0, line_dash="dash", line_color=GRAY)
fig.update_xaxes(type="category")
fig.update_layout(title_text="x048 C8 — decay-first: era-split IC, reversal diagonal + long-end momentum contrast",
                   xaxis_title="era", yaxis_title="Spearman IC", height=480)
cellplot(fig, 4, "decay_first")
