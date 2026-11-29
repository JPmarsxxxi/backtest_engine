a, b = "2022-03-13", "2022-03-27"
w = gap_bp.loc[a:b][live.loc[a:b]]
print("per coin median |tick mid - panel| bp, 2022-03-13..27:", w.abs().median().round(2).to_dict())
# does a 1h shift of the tick series fit the panel better in that window?
for sh in (-1, 0, 1):
    g = ((tmid.shift(sh) / prices - 1) * 1e4).loc[a:b][live.loc[a:b]].abs().stack().median()
    print(f"  tick mid shifted {sh:+d}h: median |gap| {g:.2f} bp")
d = (gap_bp.loc[a:b][live.loc[a:b]].abs().stack() > 1).groupby(level=0).mean()
print("share of coins off >1bp by day:", d.groupby(d.index.date).mean().round(2).to_dict())
# the >10bp gaps elsewhere: explained by panel mid = bid + (hourly MIN spread)/2 ?
SPm = SP.reindex(index=grid, columns=COINS)
pred = -(spread_bp - SPm) / 2                       # panel sits below true mid by half the excess spread
big = (gap_bp.abs() > 10) & live
print("\n>10bp gaps: corr(gap, -(close spread - hourly min spread)/2) =",
      round(np.corrcoef(gap_bp[big].stack(), pred[big].stack())[0, 1], 3), "| n =", int(big.sum().sum()))
