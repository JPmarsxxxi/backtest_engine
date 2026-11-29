# === Cell 4 — Stage 4: Single-path engine run =================================================
# FRESH STRATEGY INSTANCE. Verified in the source: Engine.run calls strategy.fit() ONLY when
# train_dates is passed (engine.py:167). A plain single-path run never calls it, so the instance
# used for Cell 2's dry-run still holds _last_t at the final bar and the ordering guard would fire
# on the engine's first (earlier) call. Construct a new one rather than depend on fit().
#
# START. The engine begins at panel.dates[0] unless told otherwise and applies no warm-up of its
# own. Our bands need 30 days of history before they exist, so starting at bar 0 would put a month
# of flat zeros into every metric. Start at the first bar with a finite band instead.
#
# TRIPWIRE (PROTOCOL 6, mandatory). Per-trade GROSS at true mids with zero costs. If net prints
# money while gross reads ~0, the edge is quote mechanics. This is what adjudicates Cell 1's Roll
# flag (mid embedded 0.6926bp vs 0.0662bp quoted, 10.5x).
import numpy as np, pandas as pd, matplotlib.pyplot as plt, time
from backtest.engine import Engine

strat4 = FlowImbalanceContinuation(size=1.0)          # fresh: see header
first_valid = hi_f[SYM].dropna().index[0]
print(f"start = {first_valid}  (first bar with a finite band; panel starts {panel.dates[0]})")
print(f"bars to run: {(panel.dates >= first_valid).sum():,}")

t0 = time.time()
engine = Engine(panel, strat4, costs=costs, liquidity=None, initial_capital=CAP)
result = engine.run(start=first_valid)
print(f"engine run: {time.time()-t0:.0f}s\n")

eq = result.equity_curve
tr = result.trades[SYM]
n_tr = int((tr.abs() > 1e-9).sum())
gross_pnl = result.gross_pnl.sum()
net_pnl = result.pnl.sum()
tot_cost = result.costs.sum()

print("ENGINE RESULT")
print(f"  final equity      ${eq.iloc[-1]:>14,.2f}   from ${CAP:,.0f}")
print(f"  net P&L           ${net_pnl:>14,.2f}   ({net_pnl/CAP:+.2%} on book)")
print(f"  gross P&L         ${gross_pnl:>14,.2f}")
print(f"  costs paid        ${tot_cost:>14,.2f}   ({tot_cost/max(gross_pnl,1e-9):.1%} of gross)")
print(f"  trade legs        {n_tr:,}   (entries+exits; Cell 2 proposed {len(traded):,})")
print(f"  max |weight|      {result.weights.abs().max().max():.2f}   (risk cap 1.00)")
print(f"  max gross exposure{result.weights.abs().sum(axis=1).max():.2f}")
notional = tr.abs().sum()
print(f"  total traded      ${notional:>14,.0f}")
print(f"  net bp per LEG    {net_pnl/notional*1e4:>+7.3f}   gross {gross_pnl/notional*1e4:+.3f}")
rt_legs = n_tr / 2
print(f"  net bp per ROUND TRIP {net_pnl/rt_legs/CAP*1e4:>+7.3f}  "
      f"(offline sealed-test figure: +1.07 before commission)")

print()
print("GROSS MID-TO-MID TRIPWIRE (mandatory)")
w_eng = result.weights[SYM]
pos_ret = (prices[SYM].pct_change().reindex(w_eng.index) * w_eng.shift(1)).dropna()
gross_bp_per_rt = pos_ret.sum() * 1e4 / rt_legs
print(f"  gross mid-to-mid, zero cost: {gross_bp_per_rt:+.3f} bp per round trip")
print(f"  net after real costs:        {net_pnl/rt_legs/CAP*1e4:+.3f} bp per round trip")
print(f"  VERDICT: gross is {'~0 -> EDGE IS QUOTE MECHANICS, STOP' if abs(gross_bp_per_rt) < 0.1 else 'clearly non-zero -> the edge is in the mid, not the quote'}")
print(f"  (Cell 1 Roll flag resolved: a continuation edge that survives on MIDS cannot be the")
print(f"   bid-ask bounce Roll was measuring.)")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
gross_eq = CAP + (result.pnl + result.costs).cumsum()
ax[0].plot(eq.index, eq.values, color=PAL[0], lw=1.4, label="net (after costs)")
ax[0].plot(gross_eq.index, gross_eq.values, color=GRAY, lw=1.1, ls="--", label="gross")
ax[0].axhline(CAP, color=PAL[7], lw=1.0, ls=":")
ax[0].set_ylabel("equity ($)"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title(f"Net ${net_pnl:,.0f} on a ${CAP:,.0f} book; costs took ${tot_cost:,.0f}",
                fontsize=10.5, loc="left")
ax[0].tick_params(axis="x", rotation=25, labelsize=7)
mo = pos_ret.groupby(pos_ret.index.to_period("M")).sum() * 1e4
ax[1].bar(range(len(mo)), mo.values,
          color=[PAL[0] if v > 0 else PAL[7] for v in mo.values])
ax[1].axhline(0, color=GRAY, lw=.8)
ax[1].set_xticks(range(len(mo)))
ax[1].set_xticklabels([str(p)[-2:] for p in mo.index], fontsize=7)
ax[1].set_ylabel("gross bp"); ax[1].set_xlabel("month")
ax[1].set_title(f"Gross by month: {(mo > 0).sum()} of {len(mo)} positive",
                fontsize=10.5, loc="left")
fig.suptitle("Cell 4 — single-path run, costs on", fontsize=12, fontweight="bold",
             x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 4, "engine_run")
