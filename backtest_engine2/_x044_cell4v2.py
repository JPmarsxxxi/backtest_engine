# === Cell 4 (v2) — Stage 4: single-path run of the FIXED-HOLD strategy ========================
# Fresh instance (Engine.run only calls fit() when train_dates is passed - engine.py:167).
# Costs unchanged from Cell 3: measured per-bar RealizedSpread + FX-anchored Commission.
# Includes the gross mid-to-mid tripwire, which has never been run on THIS strategy.
import numpy as np, pandas as pd, matplotlib.pyplot as plt, time
from backtest.engine import Engine

strat4b = FlowFixedHold()
first_valid = hi_f[SYM].dropna().index[0]
t0 = time.time()
res2 = Engine(panel, strat4b, costs=costs, liquidity=None,
              initial_capital=CAP).run(start=first_valid)
print(f"engine run: {time.time()-t0:.0f}s   strategy: {strat4b!r}\n")

eq2, tr2 = res2.equity_curve, res2.trades[SYM]
w2e = res2.weights[SYM]
n_legs = int((tr2.abs() > 1e-9).sum())
net, gross, cost = res2.pnl.sum(), res2.gross_pnl.sum(), res2.costs.sum()
side = np.sign(w2e.values)
chg = np.r_[True, side[1:] != side[:-1]]
seg = np.cumsum(chg) - 1
Dm = pd.DataFrame({"side": side, "seg": seg}, index=w2e.index)
Dm = Dm[Dm.side != 0]
n_trades = Dm.seg.nunique()

print("ENGINE RESULT")
print(f"  final equity     ${eq2.iloc[-1]:>13,.2f}  from ${CAP:,.0f}  ({net/CAP:+.2%})")
print(f"  net P&L          ${net:>13,.2f}")
print(f"  gross P&L        ${gross:>13,.2f}")
print(f"  costs            ${cost:>13,.2f}")
print(f"  round trips      {n_trades:,}   trade legs {n_legs:,}")
print(f"  max |weight|     {res2.weights.abs().max().max():.2f}")
print(f"\n  net bp per round trip   {net/n_trades/CAP*1e4:>+8.3f}"
      f"   (hand-rolled, all 14,994 overlapping triggers: +0.585)")
print(f"  gross bp per round trip {gross/n_trades/CAP*1e4:>+8.3f}")
print(f"  cost bp per round trip  {cost/n_trades/CAP*1e4:>+8.3f}")

print("\nGROSS MID-TO-MID TRIPWIRE")
pos_ret = (prices[SYM].pct_change().reindex(w2e.index) * w2e.shift(1)).dropna()
gm = pos_ret.sum() * 1e4 / n_trades
print(f"  gross mid-to-mid, zero cost: {gm:+.3f} bp per round trip")
print(f"  net after real costs:        {net/n_trades/CAP*1e4:+.3f} bp")
print(f"  VERDICT: {'gross ~0 -> quote mechanics' if abs(gm) < 0.1 else 'gross clearly non-zero'}")

mo = pos_ret.groupby(pos_ret.index.to_period("M")).sum() * 1e4
print(f"\n  gross by month: {(mo > 0).sum()} of {len(mo)} positive")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
gross_eq = CAP + (res2.pnl + res2.costs).cumsum()
ax[0].plot(eq2.index, eq2.values, color=PAL[0], lw=1.4, label="net")
ax[0].plot(gross_eq.index, gross_eq.values, color=GRAY, lw=1.1, ls="--", label="gross")
ax[0].axhline(CAP, color=PAL[7], lw=1.0, ls=":")
ax[0].set_ylabel("equity ($)"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title(f"Net ${net:,.0f} on ${CAP:,.0f}; {n_trades:,} round trips",
                fontsize=10.5, loc="left")
ax[0].tick_params(axis="x", rotation=25, labelsize=7)
ax[1].bar(range(len(mo)), mo.values, color=[PAL[0] if v > 0 else PAL[7] for v in mo.values])
ax[1].axhline(0, color=GRAY, lw=.8)
ax[1].set_xticks(range(len(mo)))
ax[1].set_xticklabels([str(p)[-2:] for p in mo.index], fontsize=7)
ax[1].set_ylabel("gross bp"); ax[1].set_xlabel("month")
ax[1].set_title(f"Gross by month: {(mo>0).sum()} of {len(mo)} positive", fontsize=10.5, loc="left")
fig.suptitle("Cell 4 v2 — fixed 60-bar hold, rollover dodged", fontsize=12,
             fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 4, "engine_run_fixedhold")
