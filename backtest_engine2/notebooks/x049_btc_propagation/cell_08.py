# =================================================================================================
# x049 CELL 8 — FTMO TRADABILITY GATE + REAL COST SANITY on the only tradable candidates (ADA, XRP)
#
# 4 of the top-5 coins (XLM, ALGO, HBAR, MATIC) are NOT on FTMO's crypto CFD menu at all -- narrows
# to ADA (z=3.04) and XRP (z=1.73). Real measured costs from data/ftmo_crypto_cost_menu.parquet.

import pandas as pd
import numpy as np

menu = pd.read_parquet(r"C:\Users\User\backtest_engine\backtest_engine2\data\ftmo_crypto_cost_menu.parquet")
menu = menu.set_index("symbol")
COMM_RT = 6.50  # flat, all crypto CFDs, x098

candidates = ["ADAUSD", "XRPUSD"]
print("FTMO real cost menu, candidates:\n", menu.loc[candidates, ["px", "spread_bp", "sp_p90", "swap_long", "swap_short"]].to_string())

for sym, coin in [("ADAUSD", "ADAUSDT"), ("XRPUSD", "XRPUSDT")]:
    spread_full = menu.loc[sym, "spread_bp"]
    rt_cost_no_swap = COMM_RT + spread_full  # commission (already RT) + spread (full, both trade events already summed per menu convention)
    print(f"\n{sym}: round-trip cost (comm+spread, no swap) = {rt_cost_no_swap:.2f} bp")

# per-era excess for ADA and XRP (XRP wasn't in TOP5, recompute quickly using the same era/placebo machinery)
eras = [("2020", "2020-01-01", "2020-12-31"), ("2021", "2021-01-01", "2021-12-31"),
        ("2022", "2022-01-01", "2022-12-31"), ("2023-Q1", "2023-01-01", "2023-03-19")]
event_dates = idx[real_anchor]
rng3 = np.random.default_rng(123)
N_REPS4 = 60

rows = []
for name, start, end in eras:
    era_mask = (event_dates >= pd.Timestamp(start, tz="UTC")) & (event_dates <= pd.Timestamp(end, tz="UTC"))
    n_era = int(era_mask.sum())
    if n_era < 10:
        continue
    anchor_era = real_anchor[era_mask]
    real_ret = (vals[anchor_era + POST, :] / vals[anchor_era, :] - 1.0) * 1e4
    real_mean = pd.DataFrame(real_ret, columns=coins).mean()
    null_means = np.empty((N_REPS4, len(coins)))
    for rep in range(N_REPS4):
        lo = np.clip(anchor_era - WINDOW_H, PRE, n_hours - POST - 1)
        hi = np.clip(anchor_era + WINDOW_H, PRE, n_hours - POST - 1)
        placebo_pos = rng3.integers(lo, hi + 1)
        null_ret = (vals[placebo_pos + POST, :] / vals[placebo_pos, :] - 1.0) * 1e4
        null_means[rep] = null_ret.mean(axis=0)
    null_mean_era = null_means.mean(axis=0)
    for j, c in enumerate(coins):
        if c in ["ADAUSDT", "XRPUSDT"]:
            rows.append({"era": name, "coin": c, "n": n_era, "excess_bp": real_mean[c] - null_mean_era[j]})

era_costs = pd.DataFrame(rows).pivot(index="coin", columns="era", values="excess_bp")[[e[0] for e in eras]]
print("\nADA / XRP era-specific excess (bp) vs real round-trip cost:")
print(era_costs.round(1).to_string())
print(f"\nADA round-trip cost: {COMM_RT + menu.loc['ADAUSD','spread_bp']:.1f} bp")
print(f"XRP round-trip cost: {COMM_RT + menu.loc['XRPUSD','spread_bp']:.1f} bp")
for coin, sym in [("ADAUSDT", "ADAUSD"), ("XRPUSDT", "XRPUSD")]:
    cost = COMM_RT + menu.loc[sym, "spread_bp"]
    print(f"\n{coin} edge/cost by era:")
    for era in era_costs.columns:
        v = era_costs.loc[coin, era]
        print(f"  {era}: excess {v:+.1f}bp / cost {cost:.1f}bp = {v/cost:+.2f}x")

import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY
fig = go.Figure()
for i, coin in enumerate(["ADAUSDT", "XRPUSDT"]):
    fig.add_trace(go.Bar(x=list(era_costs.columns), y=era_costs.loc[coin], name=coin, marker_color=PAL[i]))
ada_cost = COMM_RT + menu.loc["ADAUSD", "spread_bp"]
xrp_cost = COMM_RT + menu.loc["XRPUSD", "spread_bp"]
fig.add_hline(y=ada_cost, line_dash="dash", line_color=PAL[0], annotation_text=f"ADA cost {ada_cost:.1f}bp")
fig.add_hline(y=xrp_cost, line_dash="dot", line_color=PAL[1], annotation_text=f"XRP cost {xrp_cost:.1f}bp")
fig.add_hline(y=0, line_color=GRAY)
fig.update_layout(title_text="x049 — ADA/XRP era-specific excess vs real FTMO round-trip cost", height=440,
                   xaxis_title="era", yaxis_title="excess bp")
cellplot(fig, 8, "ada_xrp_cost_gate")
