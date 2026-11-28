# === Cell 5 — Stage 5: Risk overlay (leverage) ================================================
# NOTE ON MECHANICS: RiskConfig cannot CREATE leverage — every constraint is a shrink-only rescale
# (skills/03-risk.md §3: "they never widen weights"). A proposed weight of 1.0 under max_gross=10
# stays 1.0. So leverage comes from the strategy's `size`, and the risk caps are WIDENED to permit
# it. Anyone expecting max_leverage=10 to do the levering would be wrong.
#
# FTMO rules are hard kill switches; the engine deliberately has none (§1: a kill switch hides the
# recovery information a backtest exists to reveal). So we run WITHOUT a breaker and mark breaches
# post-hoc — showing both the true path and where the account would actually have died.
# The whole trade sits inside ONE server day (enter 18:05, exit 09:30 next morning, rollover 17:00),
# so an event's return IS its daily P&L — which is what the 5% daily rule measures.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.engine import Engine
from backtest.risk import RiskConfig
from cellplot import cellplot, PAL, GRAY

FTMO_TARGET, FTMO_DAILY, FTMO_TOTAL = 0.10, -0.05, -0.10
LEVELS = (1, 5, 10)


class FOMCEveLevered(FOMCEveOvernight):
    """Same signal, sized at `size` units of equity. Risk caps widened to permit it."""

    def __init__(self, size: float = 1.0):
        super().__init__(size)
        self.risk = RiskConfig(max_position=size, max_gross=size, max_net=size,
                               max_leverage=None, target_vol=None)

    def __repr__(self):
        return f"FOMCEveLevered(size={self.size})"


runs, rows = {}, []
for L in LEVELS:
    s = FOMCEveLevered(size=float(L))
    res = Engine(panel, s, costs=costs, liquidity=None, initial_capital=CAP).run(start=START)
    runs[L] = res
    e = res.equity_curve
    tr_ = res.trades["SPX_ON"]
    ent, ext = tr_.index[tr_ > 0], tr_.index[tr_ < 0]
    ev = np.array([(e.loc[x] / e.shift(1).loc[a] - 1) for a, x in zip(ent, ext)])
    frac = e / CAP - 1.0                                  # FTMO measures from the INITIAL balance
    n_daily = int((ev <= FTMO_DAILY).sum())
    hit_total = frac[frac <= FTMO_TOTAL]
    yrs_ = (res.metadata["end"] - res.metadata["start"]).days / 365.25
    rows.append({
        "L": L, "ret_yr": (e.iloc[-1] / CAP) ** (1 / yrs_) - 1,
        "maxDD": (e / e.cummax() - 1).min(),
        "worst_ev": ev.min(), "best_ev": ev.max(),
        "n_daily_breach": n_daily,
        "first_total_breach": hit_total.index[0] if len(hit_total) else pd.NaT,
        "max_w": res.weights.abs().max().max(),
        "max_gross": res.weights.abs().sum(axis=1).max(),
        "max_net": res.weights.sum(axis=1).abs().max(),
    })

t = pd.DataFrame(rows).set_index("L")

print("RISK VALIDATION (skills/03-risk.md §9) — caps are per-leverage")
print("  Realised weight = positions/equity, and equity is already reduced by the entry cost, so it")
print("  sits ABOVE the cap by exactly the cost fraction. The check is that the excess IS the cost,")
print("  not that the excess is zero — a naive `<= cap` test flags all three as false violations.")
# The max realised weight occurs on the event with the LARGEST entry spread, not the average one,
# so the bound is the max entry cost. (Using the mean gave a constant 1.82x "unexplained" excess —
# constant ratio across every leverage, which is itself the tell that it was purely a scale error.)
cost_frac = (sp.entry_half_bp.max() / 1e4)                   # entry-side cost, fraction of equity
for L in LEVELS:
    r = t.loc[L]
    excess = r.max_w / L - 1.0
    # equity is reduced BY the cost, so weight = L/(1-c) -> excess = c/(1-c), not c.
    c = cost_frac * L
    expect = c / (1 - c)
    ok = excess <= expect + 1e-9                              # excess explained by cost drag
    print(f"  {L:>2}x  max|w| {r.max_w:6.2f}  gross {r.max_gross:6.2f}  net {r.max_net:6.2f}  "
          f"cap {L}  excess {excess:.6%} vs cost c/(1-c) {expect:.6%}  ->  "
          f"{'OK' if ok else 'UNEXPLAINED'}")

print(f"\n{'L':>3} {'ret/yr':>8} {'maxDD':>8} {'worst ev':>9} {'best ev':>9} "
      f"{'5% daily breaches':>18} {'first -10% total':>17}")
for L in LEVELS:
    r = t.loc[L]
    fb = "never" if pd.isna(r.first_total_breach) else str(pd.Timestamp(r.first_total_breach).date())
    print(f"{L:>3} {r.ret_yr:>+7.2%} {r.maxDD:>+7.2%} {r.worst_ev:>+8.2%} {r.best_ev:>+8.2%} "
          f"{int(r.n_daily_breach):>18} {fb:>17}")

print(f"\nFTMO gates: +{FTMO_TARGET:.0%} target | {FTMO_DAILY:.0%} daily loss | {FTMO_TOTAL:.0%} total loss")
print("  A single 5% daily breach ends the challenge — the equity curve after it is fiction.")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))

e10 = runs[10].equity_curve
tr10 = runs[10].trades["SPX_ON"]
ent10, ext10 = tr10.index[tr10 > 0], tr10.index[tr10 < 0]
ev10 = np.array([(e10.loc[x] / e10.shift(1).loc[a] - 1) for a, x in zip(ent10, ext10)])

for i, L in enumerate(LEVELS):
    e = runs[L].equity_curve / CAP
    ax[0].plot(e.index, e.values, color=PAL[i], lw=1.3, label=f"{L}x")
# mark where the 10x account would actually have been KILLED — everything after the first X is
# fiction, because a 5% daily breach terminates the challenge.
e10c = runs[10].equity_curve / CAP
kill = [x for a, x in zip(ent10, ext10)
        if (runs[10].equity_curve.loc[x] / runs[10].equity_curve.shift(1).loc[a] - 1) <= FTMO_DAILY]
ax[0].scatter(kill, e10c.reindex(kill).values, marker="x", s=90, linewidths=2.2,
              color=PAL[7], zorder=5, label="10x: account killed")
ax[0].axhline(1 + FTMO_TARGET, color=PAL[1], ls="--", lw=1.0)
ax[0].set_yscale("log")
ax[0].set_ylabel("equity / initial balance (log)")
ax[0].set_title("10x compounds on paper, but is killed 3 times first", fontsize=10.5)
ax[0].legend(fontsize=8, frameon=False)
ax[0].tick_params(axis="x", rotation=30, labelsize=8)

ax[1].hist(ev10 * 100, bins=30, color=PAL[0], alpha=0.85)
ax[1].axvline(FTMO_DAILY * 100, color=PAL[7], ls="--", lw=1.4)
ax[1].text(FTMO_DAILY * 100 - 0.4, ax[1].get_ylim()[1] * 0.85, "-5% daily rule",
           color=PAL[7], fontsize=8, ha="right")
ax[1].set_xlabel("event return at 10x (%)")
ax[1].set_ylabel("events")
ax[1].set_title(f"{int((ev10 <= FTMO_DAILY).sum())} of {len(ev10)} events breach the daily rule at 10x",
                fontsize=10.5)

fig.suptitle(f"The 5% DAILY rule is what kills, not the 10% total (never hit at any leverage): "
             f"1x {t.loc[1,'ret_yr']:+.1%}/yr and safe, 10x {t.loc[10,'ret_yr']:+.1%}/yr and dead 3x",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 5, "leverage_ftmo")
