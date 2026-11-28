# =================================================================================================
# x048 CELL 5 — IMPOSTOR CHECK + COST SANITY (EDA sub-claims C3, C9)
#
# C3: is VWAP-distance volume-weighting-specific, or just trailing-return reversal / generic
# SMA-distance reversal wearing a VWAP label? Compare IC + pairwise correlation of all three.
# C9: convert IC into bp/trade (quintile long/short spread) and compare to the ~16.5bp BTC-perp
# round-trip cost already measured in #011 (alpha_log).

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

WINDOWS = {"30m": 6, "1h": 12, "4h": 48, "8h": 96}  # the surviving core region only
close = df["close"]
vol = df["volume"]
pv = close * vol

ROUND_TRIP_BP = 16.5  # #011 FTMO/BTC-perp intraday cost gate, alpha_log

rows_ic = []
rows_bp = []
corr_rows = []

for lbl, fb in WINDOWS.items():
    vwap = pv.rolling(fb).sum() / vol.rolling(fb).sum()
    dist_vwap = (close - vwap) / close

    ret_trailing = close / close.shift(fb) - 1.0          # raw trailing return over the same window
    sig_reversal = -ret_trailing                           # reversal-signed, comparable direction to dist_vwap

    sma = close.rolling(fb).mean()
    dist_sma = (close - sma) / close

    fwd = close.shift(-fb) / close - 1.0

    def ic(sig):
        pair = pd.concat([sig, fwd], axis=1).dropna()
        pair.columns = ["s", "f"]
        return pair["s"].corr(pair["f"], method="spearman") if len(pair) > 100 else np.nan

    ic_vwap = ic(dist_vwap)
    ic_trail = ic(sig_reversal)
    ic_sma = ic(dist_sma)
    rows_ic.append({"window": lbl, "vwap_dist": ic_vwap, "trailing_ret(rev-signed)": ic_trail, "sma_dist": ic_sma})

    # pairwise correlation (Pearson, on the raw un-signed measures where relevant)
    pair = pd.concat([dist_vwap, ret_trailing, dist_sma], axis=1).dropna()
    pair.columns = ["vwap", "trail", "sma"]
    corr_rows.append({"window": lbl,
                       "corr(vwap,trail)": pair["vwap"].corr(pair["trail"]),
                       "corr(vwap,sma)": pair["vwap"].corr(pair["sma"]),
                       "corr(trail,sma)": pair["trail"].corr(pair["sma"])})

    # cost sanity: quintile long/short spread on VWAP-distance
    pair2 = pd.concat([dist_vwap, fwd], axis=1).dropna()
    pair2.columns = ["dist", "fwd"]
    pair2["q"] = pd.qcut(pair2["dist"], 5, labels=False, duplicates="drop")
    q_means = pair2.groupby("q")["fwd"].mean()
    # long = bottom quintile (below VWAP), short = top quintile (above VWAP) -- matches negative IC sign
    spread_bp = (q_means.iloc[0] - q_means.iloc[-1]) * 1e4
    rows_bp.append({"window": lbl, "gross_bp_per_trade": spread_bp, "n_trades_per_window": len(pair2)})

ic_table = pd.DataFrame(rows_ic).set_index("window")
corr_table = pd.DataFrame(corr_rows).set_index("window")
bp_table = pd.DataFrame(rows_bp).set_index("window")

print("IC by construction (window rows):\n", ic_table.round(4).to_string())
print("\nPairwise correlation between constructions:\n", corr_table.round(3).to_string())
print("\nGross bp/trade (Q1-Q5 spread) vs round trip cost:\n", bp_table.round(2).to_string())
print(f"\nRound-trip cost benchmark (#011): {ROUND_TRIP_BP} bp")
for lbl in WINDOWS:
    ratio = bp_table.loc[lbl, "gross_bp_per_trade"] / ROUND_TRIP_BP
    print(f"  {lbl}: edge/cost = {ratio:.2f}x")

# plots
fig = make_subplots(rows=1, cols=2, subplot_titles=("IC: VWAP-dist vs trailing-return vs SMA-dist",
                                                       "Gross bp/trade vs round-trip cost"))
x = list(WINDOWS.keys())
fig.add_trace(go.Bar(x=x, y=ic_table["vwap_dist"], name="VWAP-dist", marker_color=PAL[0]), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=ic_table["trailing_ret(rev-signed)"], name="trailing-return", marker_color=PAL[3]), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=ic_table["sma_dist"], name="SMA-dist", marker_color=PAL[4]), row=1, col=1)

fig.add_trace(go.Bar(x=x, y=bp_table["gross_bp_per_trade"], name="gross bp/trade", marker_color=PAL[0], showlegend=False), row=1, col=2)
fig.add_hline(y=ROUND_TRIP_BP, line_dash="dash", line_color=GRAY, row=1, col=2,
              annotation_text="round-trip cost (16.5bp)")
fig.update_layout(title_text="x048 C3/C9 — impostor check + cost sanity, core reversal region", height=460)
cellplot(fig, 5, "impostor_cost")
