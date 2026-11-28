# diagnostic (not a notebook cell): reconcile engine net/event against the SPY series EXACTLY.
# The cell compared the engine's 108 executed events against on_bp filtered by (eve & keep & in_win),
# which need not be the same 108 nights. Match them by date before differencing.
import numpy as np
import pandas as pd

tr = result.trades["SPX_ON"]
entries = tr.index[tr > 0]
exits = tr.index[tr < 0]
eq = result.equity_curve
eq_prev = eq.shift(1)

# per-event cost, straight from the engine
cost_ev = np.array([result.costs.loc[e] + result.costs.loc[x] for e, x in zip(entries, exits)])
net_ev = np.array([(eq.loc[x] / eq_prev.loc[e] - 1) * 1e4 for e, x in zip(entries, exits)])
eqbase = np.array([eq_prev.loc[e] for e in entries])
cost_bp = cost_ev / eqbase * 1e4
gross_ev = net_ev + cost_bp

# the SPY series, on exactly the same nights
eve_dates = pd.DatetimeIndex([e.normalize() for e in entries])
spy = pd.Series(on_bp, index=d_now)
spy_ev = spy.reindex(eve_dates).values

print(f"matched events: {len(entries)}")
print(f"  engine gross/event   {gross_ev.mean():+.3f} bp")
print(f"  SPY    gross/event   {np.nanmean(spy_ev):+.3f} bp   (same {int(np.isfinite(spy_ev).sum())} nights)")
print(f"  difference           {gross_ev.mean() - np.nanmean(spy_ev):+.3f} bp")
print(f"  max |per-event diff| {np.nanmax(np.abs(gross_ev - spy_ev)):.4f} bp")
print()
print(f"  engine cost/event    {cost_bp.mean():+.3f} bp  (median {np.median(cost_bp):.3f})")
print(f"  Cell 3 round trip    mean {(sp.entry_half_bp + sp.exit_half_bp).mean():.3f}, "
      f"median {(sp.entry_half_bp + sp.exit_half_bp).median():.3f} bp")
print()
print(f"  engine net/event     {net_ev.mean():+.3f} bp")
print(f"  gross - cost         {gross_ev.mean() - cost_bp.mean():+.3f} bp")
print()
# what the cell's expected-net line used
in_win = (d_now >= pd.Timestamp("2013-01-01"))
cell_gross = on_bp[eve & keep & in_win]
print(f"  cell's gross set:    n={len(cell_gross)}, mean {cell_gross.mean():+.3f} bp")
print(f"  engine's event set:  n={len(entries)}, SPY mean {np.nanmean(spy_ev):+.3f} bp")
missing = set(eve_dates) - set(d_now[eve & keep & in_win])
extra = set(d_now[eve & keep & in_win]) - set(eve_dates)
print(f"  in engine not in cell set: {sorted(str(d.date()) for d in missing)}")
print(f"  in cell set not in engine: {sorted(str(d.date()) for d in extra)}")
