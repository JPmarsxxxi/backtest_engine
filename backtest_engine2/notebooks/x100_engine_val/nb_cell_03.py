# =================================================================================================
# x100 CELL 3 — COSTS.  Mandatory before any Engine.run (PROTOCOL §6).
#
# THE BILL, from SPEC.md:
#   commission  6.50 bp round trip, fixed by contract          -> Commission(bps=3.25) x 2 legs
#   spread      FTMO's fixed $1.00, a MOVING bp cost, scaled   -> RealizedSpread(half_bps=frame)
#               by measured Binance widening
#   swap        8.22 bp per rollover crossed, TRIPLED Friday,  -> custom CostModel (see below)
#               charged on BOTH sides
#
# SPREAD SOURCE — the skill's mandatory fork, and why neither branch fits (user decided (a)):
#   The fork exists because you normally do not KNOW the spread. We do: FTMO quotes a fixed $1.00,
#   and #044 confirmed it on 2.54M raw quote ticks (0.16 bp round trip = $1 at ~$62k). Estimating
#   from OHLC would (i) price BINANCE, a venue we do not trade, (ii) be daily-only per the skill,
#   and (iii) need high/low/open we did not load. So: FTMO's LEVEL x Binance's MEASURED shape.
#   `btc_hist_halfspread_hourly.parquet` is real quotes, not an OHLC estimate — the skill's
#   "measured" branch, used only for its SHAPE.
#
# >>> MISMATCH: ShortBorrow CANNOT express our swap. Surfaced in the cell-3 announcement, user
#     chose (a) — a custom CostModel. Three independent reasons ShortBorrow fails:
#       1. it charges SHORTS ONLY   (`positions.clip(upper=0.0)`)  source: costs/components.py:79-90
#          our swap is charged on BOTH sides
#       2. it charges EVERY BAR — on hourly bars that fires 24x/day, ~24x too often
#       3. it SMEARS the cost; FTMO charges it discretely at rollover, tripled Friday
#     The skill sanctions this route explicitly ("or write a custom CostModel"). We are NOT
#     duplicating an engine primitive — we are implementing one the engine does not have.
#
# THE CHECK THIS CELL EXISTS FOR. Cell 2's entry rule compares E[r] against `cost_bp()`. The engine
# charges its own model. If they disagree the strategy decides against one bill and pays another,
# and every number downstream is wrong. Verified numerically below, per-leg and round-trip.
#
# NO LIQUIDITY CAP (user decision 3(a), re-flagged from cell 1): one always-eligible asset with a
# fixed dollar spread has no ADV constraint. Consequence — `executed == proposed_trades` always, so
# cell 2's self-tracked position cannot drift from reality. Asserted in cell 4.
# =================================================================================================
from backtest.costs import Commission, CompositeCostModel, RealizedSpread
from backtest.costs.base import CostModel

# --- spread: read the PANEL FEATURE built in cell 1 — ONE source of truth ---------------------------
# RESTRUCTURED (user, 2026-09-06). The frame is no longer built here. Cell 1 attaches it to the panel
# and BOTH the strategy's entry threshold and this cost model read the same feature.
ftmo_half_bp = (0.5 * SPREAD_USD / prices[ASSET] * 1e4)          # FTMO's $1.00 alone, for the plot
half_bp_frame = feat_sp

print("=" * 108)
print("SPREAD — FTMO's contractual level, shaped by measured Binance widening")
print("=" * 108)
print(f"  FTMO $1.00 as half-bp   median {ftmo_half_bp.median():.4f}   "
      f"min {ftmo_half_bp.min():.4f} (at ${prices[ASSET].max():,.0f})   "
      f"max {ftmo_half_bp.max():.4f} (at ${prices[ASSET].min():,.0f})")
print(f"  widening multiplier     median {SHAPE.median():.2f}   p95 {SHAPE.quantile(.95):.2f}   "
      f"max {SHAPE.max():.2f}")
print(f"  charged half-bp         median {half_bp_frame[ASSET].median():.4f}   "
      f"p95 {half_bp_frame[ASSET].quantile(.95):.4f}")
print(f"  -> ROUND TRIP spread    median {2*half_bp_frame[ASSET].median():.4f} bp "
      f"(#044 measured 0.16 bp at ~$62k)")


class FTMOSwap(CostModel):
    """Overnight financing: `bp_per_night` on the FULL notional, BOTH sides, at each rollover
    crossed, tripled on the Friday roll (FTMO swap_rollover3days=5).

    STATELESS (user decision 1(a), 2026-09-06). An earlier version remembered the last date on
    self; MultiPathEngine deep-copies the strategy but NOT the cost model, so parallel folds would
    have trampled each other's memory and silently corrupted the biggest line on the bill. The
    rollover is now derived from the view: this bar is the first of a new UTC day iff the previous
    bar in the view falls on an earlier date.

    Charged as a holding_cost, which the engine calls EVERY bar (engine.py:194-198), so we return
    0.0 on every bar that is not a rollover — a discrete charge, not a smear. `positions.abs()` is
    what makes it both-sided; ShortBorrow's `clip(upper=0)` is precisely the line we cannot use.
    """

    def __init__(self, bp_per_night=8.22, friday_multiplier=3.0):
        self.bp = bp_per_night
        self.fri = friday_multiplier

    def trade_cost(self, trades, view):
        return 0.0

    def holding_cost(self, positions, view):
        idx = view.prices.index
        if len(idx) < 2 or idx[-2].normalize() == view.t.normalize():
            return 0.0                                        # not a rollover bar
        mult = self.fri if view.t.dayofweek == 5 else 1.0     # Sat bar = the Friday rollover
        return float(positions.abs().sum() * self.bp / 1e4 * mult)


costs = CompositeCostModel([
    Commission(bps=COMM_BP / 2.0),                    # 3.25 bp per leg -> 6.50 round trip
    RealizedSpread(field="half_bp"),        # reads the panel feature, PIT via the view
    FTMOSwap(bp_per_night=SWAP_BP, friday_multiplier=3.0),
])
liquidity = None                                       # user decision 3(a)

# =================================================================================================
# THE RECONCILIATION — does the engine charge what cell 2's cost_bp() assumed?
# =================================================================================================
print("\n" + "=" * 108)
print("RECONCILIATION — engine's CompositeCostModel vs the strategy's cost_bp() assumption")
print("=" * 108)
print(f"{'t':>22}{'price':>10}{'engine RT bp':>14}{'cost_bp() bp':>14}{'diff':>9}{'nights':>8}")
_rows = []
for _i in [3000, 9000, 15000, 21000, 26000]:
    _t = prices.index[_i]
    _v = panel.as_of(_t)
    _notional = 1_000_000.0
    _open = pd.Series({ASSET: _notional})
    _close = pd.Series({ASSET: -_notional})
    _tc = costs.trade_cost(_open, _v) + costs.trade_cost(_close, _v)
    _eng_rt = _tc / _notional * 1e4                                    # commission + spread only
    _sw = FTMOSwap(SWAP_BP, 3.0)
    _nights = 0.0
    for _k in range(1, HF + 1):
        _tk = prices.index[min(_i + _k, len(prices) - 1)]
        _nights += _sw.holding_cost(pd.Series({ASSET: _notional}),
                                    panel.as_of(_tk)) / _notional * 1e4
    _eng_total = _eng_rt + _nights
    _assumed = cost_bp(float(feat_sp[ASSET].iloc[_i]), HF, _t)
    _rows.append((_eng_total, _assumed))
    print(f"{str(_t):>22}{prices[ASSET].iloc[_i]:>10,.0f}{_eng_total:>14.3f}"
          f"{_assumed:>14.3f}{_eng_total-_assumed:>+9.3f}{_nights/SWAP_BP:>8.1f}")

_d = np.array([abs(a - b) for a, b in _rows])
print(f"\n  max |engine - assumed| = {_d.max():.3f} bp   mean {_d.mean():.3f} bp")
print(f"  {'AGREE — the strategy decides against the bill it pays' if _d.max() < 1.0 else 'DISAGREE — investigate before running the engine'}")

print("\n  component breakdown on a $1m round trip at the median price:")
_vm = panel.as_of(prices.index[len(prices) // 2])
for _nm, _mdl in [("commission", Commission(bps=COMM_BP / 2.0)),
                  ("spread", RealizedSpread(field="half_bp"))]:
    _c = (_mdl.trade_cost(pd.Series({ASSET: 1e6}), _vm)
          + _mdl.trade_cost(pd.Series({ASSET: -1e6}), _vm)) / 1e6 * 1e4
    print(f"    {_nm:>12} {_c:>8.3f} bp")
print(f"    {'swap/night':>12} {SWAP_BP:>8.3f} bp  (x3 on the Friday roll, BOTH sides)")

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
_rt = 2 * half_bp_frame[ASSET]
ax[0].plot(_rt.index, _rt, color=PAL[0], lw=0.8, label="charged round-trip spread")
ax[0].plot(_rt.index, 2 * ftmo_half_bp, color=GRAY, lw=1.2, ls="--",
           label="FTMO $1.00 alone (no widening)")
ax[0].axvline(TRAIN_END, color=GRAY, ls=":", lw=1.4)
ax[0].axvspan(VAL0, _rt.index.max(), color=PAL[3], alpha=.13)
ax[0].set_ylabel("bp")
ax[0].set_title("Spread is a MOVING cost — a fixed $1.00 is dear when BTC is cheap\n"
                f"median {_rt.median():.3f} bp round trip")
ax[0].legend(frameon=False, fontsize=8)

_lbl = ["commission", "spread", "swap 1 night", "swap Friday"]
_val = [COMM_BP, float(_rt.median()), SWAP_BP, 3 * SWAP_BP]
ax[1].bar(range(4), _val, color=[GRAY, PAL[0], PAL[5], PAL[7]])
for _i2, _v2 in enumerate(_val):
    ax[1].text(_i2, _v2 + 0.4, f"{_v2:.2f}", ha="center", fontsize=9)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(_lbl, fontsize=8)
ax[1].set_ylabel("bp")
ax[1].set_title("What a trade actually costs\nswap dominates — this is why crypto is intraday-only")

fig.tight_layout()
cellplot(fig, 3, "costs")
