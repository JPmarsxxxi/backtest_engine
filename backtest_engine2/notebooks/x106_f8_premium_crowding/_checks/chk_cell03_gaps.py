g = gap_bp.where(live)
big = g.abs() > 10
print("abs gap quantiles among >10bp bars:", g[big].abs().stack().quantile([.5, .9, .99]).round(1).to_dict())
print("share of live bars >10bp:", round(big.sum().sum() / live.sum().sum(), 4))
print("by spread regime: share >10bp when close spread <= p90 vs > p90:",
      round((big & (spread_bp <= spread_bp.quantile(.9))).sum().sum() / (live & (spread_bp <= spread_bp.quantile(.9))).sum().sum(), 4),
      round((big & (spread_bp > spread_bp.quantile(.9))).sum().sum() / (live & (spread_bp > spread_bp.quantile(.9))).sum().sum(), 4))
s = g[big].stack().abs().sort_values(ascending=False).head(6)
for (t, c), v in s.items():
    print(f"{t} {c}: panel {prices.loc[t, c]:.5g} | tick bid/ask {Q[(Q.utc == t) & (Q.coin == c)][['bid', 'ask']].values.round(5).tolist()} "
          f"age {age.loc[t, c]:.0f}s | gap {gap_bp.loc[t, c]:+.1f} bp | spread {spread_bp.loc[t, c]:.1f} bp")
