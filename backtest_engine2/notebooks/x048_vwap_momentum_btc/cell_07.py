# =================================================================================================
# x048 CELL 7 — DOES REAL SPREAD WIDEN DURING THE TAIL-DISLOCATION STATE? (the real C9 test)
#
# Cell 6 found the 4h/1%-tail edge (106.6bp) clears a FLAT 16.5bp round-trip assumption at 6.46x.
# But that assumption is an average; this signal only fires during large dislocations, which is
# exactly when real spread widens (the #039 WTI lesson: pooled/average cost hid a 7.2x blowout at
# the actual event). Test it directly with the MEASURED Binance hourly half-spread series.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY

SPREAD_FILE = r"C:\Users\User\backtest_engine\backtest_engine2\data\btc_hist_halfspread_hourly.parquet"
spread = pd.read_parquet(SPREAD_FILE)["half_bp"]
spread_5m = spread.reindex(df.index, method="ffill")
print("spread coverage on our panel: NaN =", spread_5m.isna().sum(), "/", len(spread_5m))

close = df["close"]
vol = df["volume"]
pv = close * vol
FB = 48  # 4h formation, the cell that cleared the cost gate at the 1% tail
vwap = pv.rolling(FB).sum() / vol.rolling(FB).sum()
dist = (close - vwap) / close

lo = dist.quantile(0.01)
hi = dist.quantile(0.99)
long_flag = dist <= lo   # extreme below-VWAP -> the leg that carried Cell 6's edge
short_flag = dist >= hi
tail_flag = long_flag | short_flag

baseline_half = spread_5m[~tail_flag]
tail_half = spread_5m[tail_flag]
long_half = spread_5m[long_flag]
short_half = spread_5m[short_flag]

print("\nHalf-spread (bp), baseline (non-tail) vs tail-state:")
print(f"  baseline : mean={baseline_half.mean():.4f}  p90={baseline_half.quantile(0.9):.4f}  p99={baseline_half.quantile(0.99):.4f}")
print(f"  tail(all): mean={tail_half.mean():.4f}  p90={tail_half.quantile(0.9):.4f}  p99={tail_half.quantile(0.99):.4f}")
print(f"  long leg : mean={long_half.mean():.4f}")
print(f"  short leg: mean={short_half.mean():.4f}")

widen_ratio_mean = tail_half.mean() / baseline_half.mean()
widen_ratio_p90 = tail_half.quantile(0.9) / baseline_half.quantile(0.9)
print(f"\nWidening ratio (tail/baseline): mean={widen_ratio_mean:.2f}x  p90={widen_ratio_p90:.2f}x")

# apply the measured widening ratio to the FTMO 16.5bp benchmark as a conservative adjustment
ROUND_TRIP_BP = 16.5
GROSS_1PCT_4H = 106.561  # from Cell 6
adjusted_cost = ROUND_TRIP_BP * widen_ratio_mean
edge_over_adjusted_cost = GROSS_1PCT_4H / adjusted_cost
print(f"\nFTMO round-trip benchmark: {ROUND_TRIP_BP} bp")
print(f"Widening-adjusted round-trip estimate: {adjusted_cost:.2f} bp")
print(f"Gross edge / adjusted cost: {edge_over_adjusted_cost:.2f}x  (vs unadjusted {GROSS_1PCT_4H/ROUND_TRIP_BP:.2f}x)")

verdict = "SURVIVES adjustment" if edge_over_adjusted_cost >= 5 else ("MARGINAL" if edge_over_adjusted_cost >= 2 else "KILLED by real spread widening")
print(f"\nC9 (tail-conditional) VERDICT: {verdict}")

# plots: distribution comparison + widening ratio bar
fig = make_subplots(rows=1, cols=2, subplot_titles=("Half-spread distribution: baseline vs tail-state",
                                                       "Edge/cost: flat assumption vs widening-adjusted"))
fig.add_trace(go.Histogram(x=baseline_half.dropna(), name="baseline", opacity=0.6, marker_color=PAL[0],
                            histnorm="probability", nbinsx=60), row=1, col=1)
fig.add_trace(go.Histogram(x=tail_half.dropna(), name="tail-state", opacity=0.6, marker_color=PAL[7],
                            histnorm="probability", nbinsx=60), row=1, col=1)
fig.update_layout(barmode="overlay")

fig.add_trace(go.Bar(x=["flat 16.5bp", f"widening-adj ({adjusted_cost:.1f}bp)"],
                      y=[GROSS_1PCT_4H/ROUND_TRIP_BP, edge_over_adjusted_cost],
                      marker_color=[PAL[0], PAL[7]], showlegend=False), row=1, col=2)
fig.add_hline(y=5, line_dash="dash", line_color=GRAY, row=1, col=2, annotation_text="5x bar")
fig.update_xaxes(title_text="half-spread, bp", row=1, col=1)
fig.update_yaxes(title_text="edge / cost", row=1, col=2)
fig.update_layout(title_text="x048 C9 — real measured spread, baseline vs 4h/1%-tail state", height=460)
cellplot(fig, 7, "spread_widening")
