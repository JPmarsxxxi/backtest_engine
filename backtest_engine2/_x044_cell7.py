# === Cell 7 — Stage 7: metrics, in Tulchinsky's five ==========================================
# part-2a Ch.4/5 definitions, verbatim:
#   Ann_return   = ann_pnl / (booksize/2)
#   IR           = mean(daily ret)/std(daily ret) * sqrt(256)
#   Turnover     = avg value traded per day / booksize          (>40% = warning)
#   Margin       = pnl / total_traded_dollar                    (~5 bps acceptable)
#   Max drawdown = largest peak-to-trough, % of (booksize/2)
# This strategy is single-sided (one instrument, no long-short book), so booksize/2 is not the
# right denominator - reported against FULL booksize, and flagged, rather than silently halving.
import numpy as np, pandas as pd
from backtest.metrics import compute_metrics

eq = res2.equity_curve
d_eq = eq.resample("1D").last().dropna()
d_ret = d_eq.pct_change().dropna()
yrs = (eq.index[-1] - eq.index[0]).days / 365.25
traded = res2.trades[SYM].abs().sum()
net = res2.pnl.sum()

ann_ret = net / CAP / yrs
ir = d_ret.mean() / d_ret.std() * np.sqrt(256)
turn = traded / yrs / 365 / CAP
margin_bp = net / traded * 1e4
run_max = eq.cummax()
dd = (eq - run_max) / CAP
maxdd = dd.min()

print("TULCHINSKY'S FIVE  (part-2a Ch.4/5)")
print(f"  {'Ann return':<16}{ann_ret:>12.2%}   on full booksize (${CAP:,.0f})")
print(f"  {'IR':<16}{ir:>12.2f}   bar: ~1.0 for a lightly-fitted alpha over 5 yrs")
print(f"  {'Daily turnover':<16}{turn:>12.1%}   bar: >40% is a WARNING")
print(f"  {'Margin':<16}{margin_bp:>12.3f} bp  bar: ~5 bp acceptable")
print(f"  {'Max drawdown':<16}{maxdd:>12.2%}   of booksize")
print(f"\n  total traded  ${traded:>16,.0f}  = {traded/CAP:,.0f}x the book over {yrs:.2f} yrs")
print(f"  trade legs    {int((res2.trades[SYM].abs()>1e-9).sum()):>16,}")

w = res2.weights[SYM]
wchg = (w.diff().abs() > 1e-9)
trnz = (res2.trades[SYM].abs() > 1e-9)
held = w.abs() > 1e-9
drift_legs = int((trnz & held & ~wchg).sum())
drift_val = res2.trades[SYM][trnz & held & ~wchg].abs().sum()
print(f"\n  DRIFT-REBALANCING (engine holds a constant WEIGHT, so a moving price forces trades)")
print(f"    legs from drift  {drift_legs:>12,} of {int(trnz.sum()):,}"
      f"  ({drift_legs/max(int(trnz.sum()),1):.1%})")
print(f"    value from drift ${drift_val:>12,.0f} of ${traded:,.0f}"
      f"  ({drift_val/traded:.1%})")
print(f"    margin excluding drift turnover: {net/(traded-drift_val)*1e4:.3f} bp")

print(f"\n  daily returns: n={len(d_ret)}, mean {d_ret.mean()*1e4:+.2f} bp, "
      f"sd {d_ret.std()*1e4:.1f} bp")
print(f"  positive days {np.mean(d_ret>0):.1%}   best {d_ret.max():+.2%}  worst {d_ret.min():+.2%}")
mo = d_ret.groupby(d_ret.index.to_period("M")).apply(lambda s: (1+s).prod()-1)
print(f"  positive months {int((mo>0).sum())} of {len(mo)}")
print("\n  ENGINE METRICS REPORT")
try:
    m = compute_metrics(res2, ann_factor=252)
    for k in ("sharpe", "sortino", "calmar", "max_drawdown", "psr"):
        if hasattr(m, k): print(f"    {k:<16}{getattr(m, k):>10.3f}")
except Exception as e:
    print("    compute_metrics:", type(e).__name__, e)
