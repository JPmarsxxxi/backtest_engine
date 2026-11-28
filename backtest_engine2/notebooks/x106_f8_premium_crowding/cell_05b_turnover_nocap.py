# Cell 5b — Turnover grid re-measured WITHOUT the Binance-volume cap (D32) + one declared extension (D34)
# 12 runs: the 8 Cell 5 settings + every 48h, 168h, ema 0.02, 0.01. All counted (D33/D34): K_cum_train 1,427 -> 1,439.
# Pick rule D29 over all 12; stopping rule D34 (one extension only).
import math
import MetaTrader5 as mt5

# FTMO per-order maximum, in coins (volume_max lots x contract size), read from the terminal (D32)
assert mt5.initialize(), mt5.last_error()
MAXCOINS = {c: mt5.symbol_info(f"{c}USD").volume_max * mt5.symbol_info(f"{c}USD").trade_contract_size for c in COINS}
mt5.shutdown()
print("FTMO max per order (coins):", MAXCOINS)

EMA.update({lam: tc.run(feat2, "ema", lam=lam) for lam in (0.02, 0.01)})
GRID5B = {}
for band in (0.05, 0.10, 0.15):
    GRID5B[f"hump_{band:.2f}"] = (F8StrategyTC(hump_k=band / mean_cost, label=f"hump avg band {band}"), feat2)
for lam in (0.5, 0.2, 0.05, 0.02, 0.01):
    GRID5B[f"ema_{lam}"] = (F8StrategyTC(label=f"ema lam={lam}"), EMA[lam])
for n in (4, 24, 48, 168):
    GRID5B[f"every_{n}h"] = (F8StrategyTC(every=n, label=f"rebalance every {n}h"), feat2)
NEW = {"ema_0.02", "ema_0.01", "every_48h", "every_168h"}

R5B = {}
for name, (strat, f) in GRID5B.items():
    t0 = time.time()
    R5B[name] = Engine(build_panel(f), strat, costs=costs, liquidity=None, initial_capital=CAPITAL).run(start=g2[0])
    print(f"ran {name}{' (NEW)' if name in NEW else ''}  [{time.time() - t0:.0f}s]")

for name, r in R5B.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    diff = (r.gross_pnl - (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max()
    assert tr_held == 0 and diff < 1e-4, (name, tr_held, diff)
    assert float(r.unfilled.abs().sum().sum()) == 0.0
print("\nchecks: $0 traded on closed/stale coin-bars, engine gross == hand mid-to-mid, $0 unfilled — all 12 runs")

mkt = (px / px.shift(1) - 1).mean(axis=1)
rows = {}
for name, r in R5B.items():
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    netw = r.positions.shift(1).sum(axis=1) / eq0
    coins_traded = (r.trades.abs() / px).iloc[1:]
    orders = np.ceil(coins_traded.div(pd.Series(MAXCOINS)) - 1e-12).clip(lower=0)
    rows[name] = {"new": "NEW" if name in NEW else "", "gross bp/h": g_ret.mean() * 1e4,
                  "of which market": (netw * mkt).iloc[1:].mean() * 1e4,
                  "cost bp/h": (r.costs / eq0).iloc[1:].mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
                  "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
                  "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
                  "turnover x/day": (r.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
                  "avg |net w|": netw.abs().mean(), "orders/trade max": orders.max().max(),
                  "final equity $": r.equity_curve.iloc[-1]}
T5B = pd.DataFrame(rows).T
num = T5B.drop(columns="new").astype(float)
print("\nTRAIN 2022-04-01 -> 2023-03-20, rank book, $100k, costs on, NO liquidity cap (D32):")
print(pd.concat([T5B[["new"]], num.round(3)], axis=1).to_string())

best = num["net Sharpe"].max()
tied = num[num["net Sharpe"] >= best - 0.1].sort_values("turnover x/day")
FROZEN5B = tied.index[0]
edge = FROZEN5B in ("ema_0.01", "every_168h")
print(f"\nPICK (D29 rule over 12): {FROZEN5B} | net Sharpe {num.loc[FROZEN5B, 'net Sharpe']:.2f}, net "
      f"{num.loc[FROZEN5B, 'net bp/h']:+.3f} bp/h, gross {num.loc[FROZEN5B, 'gross bp/h']:+.3f} (t {num.loc[FROZEN5B, 'gross t']:.2f}), "
      f"turnover {num.loc[FROZEN5B, 'turnover x/day']:.2f}x/day"
      + (f" | ties within 0.1: {list(tied.index)}" if len(tied) > 1 else "")
      + (" | BEST AT EDGE OF TESTED RANGE (D34: no further extension)" if edge else ""))
print("K_cum_train after this cell: 1,439")

import plotly.graph_objects as go
fig = go.Figure()
fam = {"hump": PAL[0], "ema": PAL[1], "every": PAL[3]}
for name, row in num.iterrows():
    col = next(v for k, v in fam.items() if name.startswith(k))
    fig.add_trace(go.Scatter(x=[row["turnover x/day"]], y=[row["gross bp/h"]], mode="markers+text", text=[name],
                             textposition="top center", showlegend=False,
                             marker=dict(size=11, color=col, line=dict(width=2 if name in NEW else 0, color="#222"))))
    fig.add_trace(go.Scatter(x=[row["turnover x/day"]], y=[row["cost bp/h"]], mode="markers", showlegend=False,
                             marker=dict(size=8, color=col, symbol="x")))
fig.add_hline(y=0, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"No cap: gross (dots) vs cost (x) per hour by turnover; pick {FROZEN5B} "
                        f"net {num.loc[FROZEN5B, 'net bp/h']:+.2f} bp/h (outlined = extension)",
                  xaxis_title="turnover, x equity per day (log)", xaxis_type="log", yaxis_title="bp per hour")
cellplot(fig, 5, "nocap_gross_vs_turnover")
