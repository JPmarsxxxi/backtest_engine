# =================================================================================================
# x048 CELL 6 — TAIL CONCENTRATION CHECK (extends C7 shape / C9 economics)
#
# Does the extreme tail of VWAP-distance carry disproportionately more edge than the quintile mean
# (Cell 5) suggested? Decile shape + bp spread at 20/10/5/2/1% cutoffs, for the two least-bad windows.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

WINDOWS = {"30m": 6, "4h": 48}
close = df["close"]
vol = df["volume"]
pv = close * vol
ROUND_TRIP_BP = 16.5

CUTS = [0.20, 0.10, 0.05, 0.02, 0.01]  # fraction in each tail bucket

decile_curves = {}
tail_table_rows = []

for lbl, fb in WINDOWS.items():
    vwap = pv.rolling(fb).sum() / vol.rolling(fb).sum()
    dist = (close - vwap) / close
    fwd = close.shift(-fb) / close - 1.0
    pair = pd.concat([dist, fwd], axis=1).dropna()
    pair.columns = ["dist", "fwd"]

    # decile shape
    pair["decile"] = pd.qcut(pair["dist"], 10, labels=False, duplicates="drop")
    dec_means = pair.groupby("decile")["fwd"].mean() * 1e4
    decile_curves[lbl] = dec_means

    # tail spreads at various cutoffs
    for frac in CUTS:
        lo = pair["dist"].quantile(frac)
        hi = pair["dist"].quantile(1 - frac)
        long_leg = pair.loc[pair["dist"] <= lo, "fwd"].mean()
        short_leg = pair.loc[pair["dist"] >= hi, "fwd"].mean()
        n_long = (pair["dist"] <= lo).sum()
        n_short = (pair["dist"] >= hi).sum()
        spread_bp = (long_leg - short_leg) * 1e4
        tail_table_rows.append({"window": lbl, "tail_frac_each_side": frac,
                                 "gross_bp_per_trade": spread_bp,
                                 "edge_over_cost": spread_bp / ROUND_TRIP_BP,
                                 "n_each_leg": min(n_long, n_short)})

tail_table = pd.DataFrame(tail_table_rows)
print("Tail spread by cutoff (window x fraction-per-side):\n", tail_table.round(3).to_string(index=False))

print("\nRatio of 1%-tail spread to 20%-quintile spread (is edge tail-concentrated?):")
for lbl in WINDOWS:
    sub = tail_table[tail_table["window"] == lbl].set_index("tail_frac_each_side")
    ratio = sub.loc[0.01, "gross_bp_per_trade"] / sub.loc[0.20, "gross_bp_per_trade"]
    print(f"  {lbl}: 1%-tail / 20%-quintile = {ratio:.2f}x")

# plots: decile shape (left) + tail-cutoff sweep vs cost line (right)
fig = make_subplots(rows=1, cols=2, subplot_titles=("Forward return by distance-decile (shape)",
                                                       "Gross bp/trade by tail cutoff vs round-trip cost"))
for i, (lbl, dec) in enumerate(decile_curves.items()):
    fig.add_trace(go.Scatter(x=list(dec.index), y=dec.values, mode="lines+markers", name=lbl,
                              line=dict(color=PAL[i], width=1.8)), row=1, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=GRAY, row=1, col=1)

for i, lbl in enumerate(WINDOWS):
    sub = tail_table[tail_table["window"] == lbl]
    fig.add_trace(go.Scatter(x=[f"{int(c*100)}%" for c in sub["tail_frac_each_side"]],
                              y=sub["gross_bp_per_trade"], mode="lines+markers", name=lbl,
                              line=dict(color=PAL[i], width=1.8), showlegend=False), row=1, col=2)
fig.add_hline(y=ROUND_TRIP_BP, line_dash="dash", line_color=GRAY, row=1, col=2,
              annotation_text="round-trip cost (16.5bp)")
fig.update_xaxes(title_text="distance decile (0=most below VWAP)", row=1, col=1)
fig.update_xaxes(title_text="tail fraction per side", row=1, col=2)
fig.update_layout(title_text="x048 — tail concentration check: is the edge bigger at the extremes?", height=460)
cellplot(fig, 6, "tail_check")
