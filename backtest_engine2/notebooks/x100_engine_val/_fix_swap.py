"""Make FTMOSwap stateless before the VAL run (user decision 1(a), 2026-09-06).

Was: self._last_date remembered across calls. MultiPathEngine deep-copies the STRATEGY, not the
cost model, so every fold would share one object and under joblib parallelism the folds would
trample each other's _last_date — silently corrupting the largest component of the bill.

Now: "is this the first bar of a new UTC day?" is derived from the view itself. Stateless,
parallel-safe, identical single-path behaviour.
"""
import ast

p = "nb_cell_03.py"
s = open(p, encoding="utf-8").read()
Q3 = '"' * 3

old = s[s.index("class FTMOSwap(CostModel):"):s.index("costs = CompositeCostModel([")]

new = "class FTMOSwap(CostModel):\n" + \
    "    " + Q3 + """Overnight financing: `bp_per_night` on the FULL notional, BOTH sides, at each rollover
    crossed, tripled on the Friday roll (FTMO swap_rollover3days=5).

    STATELESS (user decision 1(a), 2026-09-06). An earlier version remembered the last date on
    self; MultiPathEngine deep-copies the strategy but NOT the cost model, so parallel folds would
    have trampled each other's memory and silently corrupted the biggest line on the bill. The
    rollover is now derived from the view: this bar is the first of a new UTC day iff the previous
    bar in the view falls on an earlier date.

    Charged as a holding_cost, which the engine calls EVERY bar (engine.py:194-198), so we return
    0.0 on every bar that is not a rollover — a discrete charge, not a smear. `positions.abs()` is
    what makes it both-sided; ShortBorrow's `clip(upper=0)` is precisely the line we cannot use.
    """ + Q3 + """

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


"""

s = s.replace(old, new)

# the reconciliation constructed a stateful instance and primed _last_date; no longer needed
s = s.replace("""    _sw = FTMOSwap(SWAP_BP, 3.0)
    _sw._last_date = _t.normalize()
    _nights = 0.0""",
              """    _sw = FTMOSwap(SWAP_BP, 3.0)
    _nights = 0.0""")

open(p, "w", encoding="utf-8").write(s)
ast.parse(open(p, encoding="utf-8").read())
print("FTMOSwap is now stateless -> SYNTAX OK")
