# =================================================================================================
# x048 CELL 8 — ROLLING PIT-SAFE THRESHOLD: window sensitivity (14d / 30d / 90d)
#
# Cell 6's 106.6bp number used a WHOLE-SAMPLE quantile (lookahead: at any past bar it "knew" the
# extremity of moves that hadn't happened yet). This builds the causal version -- rolling quantile,
# using only trailing data -- and checks how much of that edge survives, and whether the window
# length matters, before committing to it in the engine's Cell 1.
#
# Long-only (Cell 6: the short leg showed no real mirror-image edge at 4h).

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

FB = 48  # 4h formation/hold, the surviving cell
close = df["close"]
dist = df["roll_dist"]  # already built in Cell 2: (close - rolling_4h_vwap)/close
fwd = close.shift(-FB) / close - 1.0

ROUND_TRIP_BP_REAL = 8.0  # corrected FTMO estimate from this session (commission 6.5bp + measured
                           # BTCUSD spread ~0.13bp + ~17% chance of one rollover crossed at 4h)

WINDOWS_D = {"14d": 14 * 288, "30d": 30 * 288, "90d": 90 * 288}

rows = []
for lbl, w in WINDOWS_D.items():
    thresh_lo = dist.rolling(w, min_periods=w // 2).quantile(0.01)
    long_flag = dist <= thresh_lo
    pair = pd.concat([long_flag, fwd], axis=1).dropna()
    pair.columns = ["flag", "fwd"]
    entries = pair[pair["flag"]]
    n = len(entries)
    gross_bp = entries["fwd"].mean() * 1e4 if n > 0 else np.nan
    baseline_bp = pair.loc[~pair["flag"], "fwd"].mean() * 1e4
    rows.append({"window": lbl, "n_entries": n, "gross_bp_per_trade": gross_bp,
                 "baseline_bp": baseline_bp, "excess_bp": gross_bp - baseline_bp,
                 "edge_over_real_cost": gross_bp / ROUND_TRIP_BP_REAL})

result = pd.DataFrame(rows).set_index("window")
print("Causal (PIT-safe) rolling-threshold long-only entries, 4h formation/4h hold:\n",
      result.round(3).to_string())
print(f"\nFor comparison, Cell 6's WHOLE-SAMPLE-quantile (lookahead) long leg: ~+8.3bp/decile-avg, "
      f"106.6bp at the 1% quantile spread (long-short).")
print(f"Real FTMO round-trip cost estimate (corrected this session): {ROUND_TRIP_BP_REAL} bp")

for lbl in WINDOWS_D:
    r = result.loc[lbl]
    print(f"  {lbl}: n={int(r['n_entries'])}  gross={r['gross_bp_per_trade']:.2f}bp  "
          f"edge/cost={r['edge_over_real_cost']:.2f}x")

# plot: gross bp/trade by window (causal) vs the lookahead benchmark line, + trade count
fig = make_subplots(rows=1, cols=2, subplot_titles=("Causal gross bp/trade (long only) by threshold window",
                                                       "Entry count over 3.2yr discovery sample"))
x = list(WINDOWS_D.keys())
fig.add_trace(go.Bar(x=x, y=result["gross_bp_per_trade"], marker_color=PAL[0], showlegend=False), row=1, col=1)
fig.add_hline(y=ROUND_TRIP_BP_REAL, line_dash="dash", line_color=GRAY, row=1, col=1,
              annotation_text=f"real cost ({ROUND_TRIP_BP_REAL}bp)")
fig.add_trace(go.Bar(x=x, y=result["n_entries"], marker_color=PAL[3], showlegend=False), row=1, col=2)
fig.update_layout(title_text="x048 — PIT-safe rolling threshold, window sensitivity", height=440)
cellplot(fig, 8, "threshold_sensitivity")
