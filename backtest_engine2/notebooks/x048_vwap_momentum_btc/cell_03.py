# =================================================================================================
# x048 CELL 3 — CORE SCAN: formation x hold IC grid (EDA sub-claim C5)
#
# sign of (price - VWAP) at formation window `f`, does it predict forward return over hold window
# `h`? Spearman IC, pooled discovery sample (2020-01 -> 2023-03), ALL BARS / OVERLAPPING (cheap first
# pass -- effective-N correction deferred to whatever cells look promising, Cell 4).
#
# Rolling VWAP: continuous formation window, 7x7 grid vs hold.
# Session VWAP: reset frequency (daily / weekly) is the only "formation" analog it has -> 2 flavors
# x 7 holds, not forced into the same 7x7 shape as rolling.
#
# Windows (5m bars, 288/day): 30m=6, 1h=12, 4h=48, 8h=96, 1d=288, 3d=864, 7d=2016.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY, DIV

WINDOWS = {"30m": 6, "1h": 12, "4h": 48, "8h": 96, "1d": 288, "3d": 864, "7d": 2016}
labels = list(WINDOWS.keys())

close = df["close"]
vol = df["volume"]
pv = close * vol

# ---- rolling VWAP grid: formation x hold ----
roll_ic = pd.DataFrame(index=labels, columns=labels, dtype=float)
roll_n = pd.DataFrame(index=labels, columns=labels, dtype=float)

fwd_ret_cache = {}
for hl, hb in WINDOWS.items():
    fwd_ret_cache[hl] = close.shift(-hb) / close - 1.0

for fl, fb in WINDOWS.items():
    vwap = pv.rolling(fb).sum() / vol.rolling(fb).sum()
    dist = (close - vwap) / close
    for hl, hb in WINDOWS.items():
        pair = pd.concat([dist, fwd_ret_cache[hl]], axis=1).dropna()
        pair.columns = ["dist", "fwd"]
        if len(pair) < 100:
            continue
        ic = pair["dist"].corr(pair["fwd"], method="spearman")
        roll_ic.loc[fl, hl] = ic
        roll_n.loc[fl, hl] = len(pair)

print("ROLLING VWAP IC grid (formation rows x hold cols):\n", roll_ic.round(4).to_string())
print("\nmax |IC| cell:", roll_ic.abs().stack().idxmax(), "=", round(float(roll_ic.abs().stack().max()), 4))

# ---- session VWAP: daily-reset and weekly-reset, x hold ----
day = df.index.date
iso = df.index.isocalendar()
yw = np.array([f"{y}-{w:02d}" for y, w in zip(iso["year"], iso["week"])])

sess_daily_vwap = pv.groupby(day).cumsum() / vol.groupby(day).cumsum()
sess_weekly_vwap = pv.groupby(yw).cumsum() / vol.groupby(yw).cumsum()

sess_daily_dist = (close - sess_daily_vwap) / close
sess_weekly_dist = (close - sess_weekly_vwap) / close

sess_ic = pd.DataFrame(index=["daily-reset", "weekly-reset"], columns=labels, dtype=float)
for hl, hb in WINDOWS.items():
    for name, dist in [("daily-reset", sess_daily_dist), ("weekly-reset", sess_weekly_dist)]:
        pair = pd.concat([dist, fwd_ret_cache[hl]], axis=1).dropna()
        pair.columns = ["dist", "fwd"]
        ic = pair["dist"].corr(pair["fwd"], method="spearman")
        sess_ic.loc[name, hl] = ic

print("\nSESSION VWAP IC (reset flavor rows x hold cols):\n", sess_ic.round(4).to_string())

THRESH = 0.02
flagged = []
for fl in labels:
    for hl in labels:
        v = roll_ic.loc[fl, hl]
        if pd.notna(v) and abs(v) >= THRESH:
            flagged.append(("rolling", fl, hl, v))
for name in sess_ic.index:
    for hl in labels:
        v = sess_ic.loc[name, hl]
        if pd.notna(v) and abs(v) >= THRESH:
            flagged.append((name, "-", hl, v))
print(f"\nCells with |IC| >= {THRESH}: {len(flagged)}")
for row in sorted(flagged, key=lambda r: -abs(r[3])):
    print(f"  {row[0]:>14s}  formation={row[1]:>4s}  hold={row[2]:>4s}  IC={row[3]:+.4f}")

verdict = "supported (at least one cell clears the flag threshold)" if flagged else "REFUTED (grid uniformly near-zero)"
print(f"\nC5 VERDICT: {verdict}")

# ---- plots ----
fig = make_subplots(rows=1, cols=2, column_widths=[0.7, 0.3],
                     subplot_titles=("Rolling VWAP: IC by formation x hold", "Session VWAP: IC by reset x hold"))

z = roll_ic.values.astype(float)
vmax = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 0.01
fig.add_trace(go.Heatmap(z=z, x=labels, y=labels, colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]],
                          zmid=0, zmin=-vmax, zmax=vmax, colorbar=dict(title="IC", x=0.62)), row=1, col=1)

zs = sess_ic.values.astype(float)
fig.add_trace(go.Heatmap(z=zs, x=labels, y=list(sess_ic.index), colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]],
                          zmid=0, zmin=-vmax, zmax=vmax, showscale=False), row=1, col=2)

fig.update_xaxes(title_text="hold window", row=1, col=1)
fig.update_yaxes(title_text="formation window", row=1, col=1)
fig.update_xaxes(title_text="hold window", row=1, col=2)
fig.update_layout(title_text=f"x048 C5 — VWAP-distance -> forward return, Spearman IC (pooled, overlapping, n~338k)", height=460)
cellplot(fig, 3, "ic_grid")
