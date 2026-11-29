# === Cell 4 — Stage 4: Single-path engine run =================================================
# First run with real money attached. Costs ON (measured, Cell 3). No liquidity cap (no volume).
# No warmup: the signal is an indicator with ZERO lookback, so `start` is set by cost-data coverage
# (2013+, Cell 3) rather than by feature warmup — a deliberate departure from the canonical
# run(start=panel.dates[252]) shape in skills/05-engine-single-path.md §9.
# NOT calling result.summary() here — that is Stage 7 (§11).
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.engine import Engine
from cellplot import cellplot, PAL, GRAY

START = "2013-01-01"
CAP = 1_000_000

engine = Engine(panel, strat, costs=costs, liquidity=None, initial_capital=CAP)
result = engine.run(start=START)

eq = result.equity_curve
md = result.metadata

print(f"Bars:                 {len(eq):,}")
print(f"Rebalances:           {md['n_rebalances']:,}")
print(f"Date range:           {md['start'].date()} -> {md['end'].date()}")
print(f"Initial:              ${md['initial_capital']:>12,.0f}")
print(f"Final equity:         ${eq.iloc[-1]:>12,.0f}")
print(f"Total return:         {(eq.iloc[-1] / md['initial_capital'] - 1):+.2%}")
print(f"Total costs:          ${result.costs.sum():>12,.0f}")
print(f"Max position weight:  {result.weights.abs().max().max():.2%}   (risk cap 100%)")
print(f"Max gross exposure:   {result.weights.abs().sum(axis=1).max():.2%}")

# ---- reconcile the engine against the hand arithmetic ------------------------------------------
tr = result.trades["SPX_ON"]
entries = tr.index[tr > 0]
exits = tr.index[tr < 0]
n_ev = min(len(entries), len(exits))
eq_prev = eq.shift(1)
net_bp = np.array([(eq.loc[x] / eq_prev.loc[e] - 1) * 1e4
                   for e, x in zip(entries[:n_ev], exits[:n_ev])])

in_win = (d_now >= pd.Timestamp(START))
gross_win = on_bp[eve & keep & in_win].mean()      # keep = isfinite only; zero-gap nights included
rt_cost = (sp.entry_half_bp + sp.exit_half_bp).mean()   # MEAN, to match realised cost per event

print(f"\n  events executed      {n_ev}   (entries {len(entries)}, exits {len(exits)})")
print(f"  gross/event (SPY)    {gross_win:+.2f} bp   [2013+ eve nights, Cell 1 series]")
print(f"  measured cost        {rt_cost:.2f} bp round trip   [Cell 3 mean]")
print(f"  expected net         {gross_win - rt_cost:+.2f} bp")
print(f"  ENGINE net/event     {net_bp.mean():+.2f} bp   <- must agree with the line above")
print(f"  hit rate             {(net_bp > 0).mean():.1%}")
print(f"  cost drag realised   {result.costs.sum() / CAP * 1e4 / n_ev:.2f} bp/event")

yrs = (md["end"] - md["start"]).days / 365.25
print(f"\n  net return/yr        {(eq.iloc[-1] / CAP) ** (1 / yrs) - 1:+.2%}   over {yrs:.1f} yrs, "
      f"{n_ev / yrs:.1f} trades/yr")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))

gross_eq = CAP + (result.pnl + result.costs).cumsum()
ax[0].plot(eq.index, eq.values, color=PAL[0], label="net of measured costs")
ax[0].plot(gross_eq.index, gross_eq.values, color=GRAY, ls="--", lw=1.2, label="gross (costs added back)")
ax[0].axhline(CAP, color=GRAY, lw=0.8)
ax[0].set_ylabel("equity ($)")
ax[0].set_title(f"Costs take {result.costs.sum():,.0f} of "
                f"{gross_eq.iloc[-1] - CAP:,.0f} USD gross "
                f"({result.costs.sum() / (gross_eq.iloc[-1] - CAP):.0%})", fontsize=10.5)
ax[0].legend(fontsize=8, frameon=False)
ax[0].tick_params(axis="x", rotation=30, labelsize=8)

ax[1].scatter(entries[:n_ev], net_bp, s=22,
              color=np.where(net_bp > 0, PAL[0], PAL[7]))
ax[1].axhline(0, color=GRAY, lw=0.9)
ax[1].axhline(net_bp.mean(), color=PAL[1], ls="--", lw=1.3)
ax[1].text(entries[0], net_bp.mean() + 12, f"mean {net_bp.mean():+.1f} bp",
           color=PAL[1], fontsize=8)
ax[1].set_ylabel("net return per event (bp)")
ax[1].set_title(f"{(net_bp > 0).mean():.0%} of events positive, but the spread is wide", fontsize=10.5)
ax[1].tick_params(axis="x", rotation=30, labelsize=8)

fig.suptitle(f"{n_ev} events, {net_bp.mean():+.1f} bp/event net "
             f"-> {(eq.iloc[-1] / CAP) ** (1 / yrs) - 1:+.2%}/yr on {n_ev / yrs:.0f} trades/yr",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 4, "engine_run")
