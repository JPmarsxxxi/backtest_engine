# =================================================================================================
# x049 CELL 9 — ALL FTMO-TRADABLE COINS: pooled excess vs real cost, properly, not just the top-2 by z
# =================================================================================================
import pandas as pd
import numpy as np

menu = pd.read_parquet(r"C:\Users\User\backtest_engine\backtest_engine2\data\ftmo_crypto_cost_menu.parquet").set_index("symbol")
COMM_RT = 6.50

FTMO_MAP = {"BTCUSDT": "BTCUSD", "ETHUSDT": "ETHUSD", "LTCUSDT": "LTCUSD", "BCHUSDT": "BCHUSD",
            "BNBUSDT": "BNBUSD", "ADAUSDT": "ADAUSD", "DOGEUSDT": "DOGEUSD", "XRPUSDT": "XRPUSD"}
# (SOL, DOT not in our 19-coin coverage panel -- not present in binance_hourly_top50_pool with full 2020 history)

rows = []
for coin, sym in FTMO_MAP.items():
    j = coins.index(coin)
    excess = sig_df.loc[coin, "excess"]
    z = sig_df.loc[coin, "z"]
    cost = COMM_RT + menu.loc[sym, "spread_bp"]
    rows.append({"coin": coin, "pooled_excess_bp": excess, "z": z, "real_cost_bp": cost,
                 "edge_over_cost": excess / cost})

ftmo_tradable = pd.DataFrame(rows).set_index("coin").sort_values("edge_over_cost", ascending=False)
print("ALL FTMO-tradable coins (from our 19-coin panel), pooled h=+48h, real costs:\n",
      ftmo_tradable.round(2).to_string())

import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY
fig = go.Figure()
fig.add_trace(go.Bar(x=ftmo_tradable.index, y=ftmo_tradable["edge_over_cost"],
                      marker_color=[PAL[0] if v >= 5 else (PAL[3] if v >= 2 else GRAY)
                                    for v in ftmo_tradable["edge_over_cost"]]))
fig.add_hline(y=5, line_dash="dash", line_color=GRAY, annotation_text="5x bar")
fig.update_layout(title_text="x049 — ALL FTMO-tradable coins: pooled edge/real-cost (h=+48h)",
                   yaxis_title="edge / cost", height=440)
cellplot(fig, 9, "all_ftmo_coins_edge_cost")
