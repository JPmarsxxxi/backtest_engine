# === Cell 4b — DIAGNOSTIC: why does the engine disagree with the offline arithmetic? ===========
# Cell 4 produced 77,586 trade legs against 31,012 proposed, and gross P&L NEGATIVE where the
# offline calc says +1.07 bp/trade. Two candidate causes, tested separately:
#   (A) drift-rebalancing - the engine targets a constant WEIGHT, so a position drifts off 1.0 as
#       the price moves and gets traded back every bar. Explains turnover, should NOT flip gross.
#   (B) a return-attribution difference - an extra or missing bar of lag between the engine's
#       weight path and my offline entry/exit arithmetic. THIS would flip gross.
# Walk individual trades bar by bar and compare like for like.
import numpy as np, pandas as pd, matplotlib.pyplot as plt

w = result.weights[SYM]
tr = result.trades[SYM]
px = prices[SYM].reindex(w.index)

# ---- (A) is the turnover drift-rebalancing? ---------------------------------------------------
w_chg = (w.diff().abs() > 1e-9)
tr_nz = (tr.abs() > 1e-9)
print("(A) TURNOVER")
print(f"  bars where the TARGET WEIGHT changed : {int(w_chg.sum()):,}")
print(f"  bars where the engine TRADED         : {int(tr_nz.sum()):,}")
print(f"  traded WITHOUT a weight change       : {int((tr_nz & ~w_chg).sum()):,}"
      f"   <- drift-rebalancing")
held = (w.abs() > 1e-9)
print(f"  bars holding a position              : {int(held.sum()):,}")
print(f"  => the engine trades on {int((tr_nz & held & ~w_chg).sum()):,} of {int(held.sum()):,} "
      f"holding bars purely to restore the weight")

# ---- (B) return attribution: rebuild the offline number from engine objects -------------------
print("\n(B) RETURN ATTRIBUTION - three ways to price the SAME position path")
r1 = (px.pct_change() * w.shift(1)).sum() * 1e4          # engine weights, weights lagged
r2 = (px.pct_change() * w).sum() * 1e4                   # engine weights, NOT lagged
print(f"  sum(ret_t * w_{{t-1}})  = {r1:>10.1f} bp   (position set at t-1 earns t-1 -> t)")
print(f"  sum(ret_t * w_t)      = {r2:>10.1f} bp   (position set at t earns t-1 -> t: LOOK-AHEAD)")

# offline arithmetic on the SAME weight path: entry/exit prices only
side = np.sign(w.values)
chg = np.r_[True, side[1:] != side[:-1]]
seg = np.cumsum(chg) - 1
dfm = pd.DataFrame({"side": side, "seg": seg, "px": px.values}, index=w.index)
dfm = dfm[dfm.side != 0]
g = dfm.groupby("seg")
offl = ((g.px.last() / g.px.first() - 1) * 1e4 * g.side.first())
print(f"  offline style (entry->exit price only, same path): {offl.sum():>10.1f} bp "
      f"over {len(offl):,} trades  = {offl.mean():+.3f} bp/trade")
print(f"  engine gross P&L in bp of book: {result.gross_pnl.sum()/CAP*1e4:>10.1f} bp")

print("\n  RECONCILIATION")
print(f"    engine gross ({result.gross_pnl.sum()/CAP*1e4:.1f} bp) vs sum(ret*w.shift(1)) "
      f"({r1:.1f} bp): {'MATCH' if abs(result.gross_pnl.sum()/CAP*1e4 - r1) < abs(r1)*0.2 else 'DISAGREE'}")
print(f"    sum(ret*w.shift(1)) ({r1:.1f}) vs offline entry/exit ({offl.sum():.1f}): "
      f"{'MATCH' if abs(r1-offl.sum()) < abs(offl.sum())*0.2 + 50 else 'DISAGREE'}")

# ---- walk three real trades --------------------------------------------------------------------
print("\n  THREE TRADES, BAR BY BAR")
segs = [s for s in offl.index[:400] if (dfm.seg == s).sum() >= 4][:3]
for s in segs:
    blk = dfm[dfm.seg == s]
    i0, i1 = blk.index[0], blk.index[-1]
    ext = w.loc[:i1].index[-len(blk)-1:]
    print(f"\n   trade seg {s}: side {blk.side.iloc[0]:+.0f}, {len(blk)} bars, "
          f"{i0.strftime('%m-%d %H:%M')} -> {i1.strftime('%H:%M')}")
    print(f"     {'time':<8}{'w':>6}{'px':>11}{'ret bp':>9}{'trade $':>12}{'cost $':>9}")
    for ts in ext:
        rb = (px.loc[ts]/px.shift(1).loc[ts]-1)*1e4 if ts != ext[0] else np.nan
        print(f"     {ts.strftime('%H:%M'):<8}{w.loc[ts]:>6.2f}{px.loc[ts]:>11.2f}"
              f"{rb:>9.2f}{tr.loc[ts]:>12,.0f}{result.costs.loc[ts]:>9.2f}")
    print(f"     entry->exit: {(blk.px.iloc[-1]/blk.px.iloc[0]-1)*1e4*blk.side.iloc[0]:+.2f} bp")
