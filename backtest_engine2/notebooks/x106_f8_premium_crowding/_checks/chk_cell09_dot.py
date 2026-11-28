print("median (tick mid - FTMO H1 price) bp on TEST by coin:", gapt.median().round(2).to_dict())
print("share of the 4,700 'both close' bars that are DOT:", round((At[At.verdict.str.startswith('both close')].coin == 'DOT').mean(), 3))
d = gapt["DOT"].dropna(); print("DOT gap: median %.1f bp, IQR %.1f..%.1f bp, hour-to-hour change in the gap: median |Δ| %.2f bp" %
      (d.median(), d.quantile(.25), d.quantile(.75), d.diff().abs().median()))
