mkt = (px / px.shift(1) - 1).mean(axis=1)                       # equal-weight 7-coin market, hourly
print("gross split: market-exposure part vs dollar-neutral part (bp/h), and avg |net weight|")
for name in ["baseline (Cell 4 rank_d0)", "hump_0.15", "ema_0.05", "every_4h", "every_24h"]:
    r = R5[name]; eq0 = r.equity_curve.shift(1)
    netw = (r.positions.shift(1).sum(axis=1) / eq0)
    g = r.gross_pnl / eq0
    mkt_part = netw * mkt
    print(f"  {name:28s} gross {g.mean()*1e4:+.3f} = market {mkt_part.mean()*1e4:+.3f} + neutral {(g - mkt_part).mean()*1e4:+.3f} "
          f"| avg |net w| {netw.abs().mean():.3f} | unfilled share of wanted trades "
          f"{r.unfilled.abs().sum().sum() / (r.unfilled.abs().sum().sum() + r.trades.abs().sum().sum()):.0%}")
r = R5["every_24h"]; eq0 = r.equity_curve.shift(1)
uf = r.unfilled.abs().sum(); print("every_24h unfilled $ by coin:", uf.round(0).to_dict())
