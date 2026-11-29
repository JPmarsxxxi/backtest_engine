"""Make q_in / q_out per-instance so the BOOK'S rule can be run without touching anything else.

Crossing #1 hard-coded module-level Q_IN=0.90. The book's threshold is indifference, q=0.50
(ch11:262, ch12:92). Parameterising is the minimal change that lets cell 5 run the faithful rule
with every other input byte-identical, so the comparison isolates the one deviation.
"""
import ast

p = "nb_cell_02.py"
s = open(p, encoding="utf-8").read()

s = s.replace(
    """    def __init__(self, asset, feature="retail_z", spread_field="half_bp"):
        self.asset = asset
        self.feature = feature
        self.spread_field = spread_field
        self.reset()""",
    """    def __init__(self, asset, feature="retail_z", spread_field="half_bp",
                 q_in=Q_IN, q_out=Q_OUT):
        self.asset = asset
        self.feature = feature
        self.spread_field = spread_field
        self.q_in = q_in            # BOOK: indifference is 0.50 (ch11:262, ch12:92)
        self.q_out = q_out
        self.reset()""")

s = s.replace(
    """            if self.pos_side == 0.0:                                   # flat -> maybe enter
                if (yhat - c) / sv > norm.ppf(Q_IN):
                    self.pos_side, self.pos_bar = +SIZE, i
                elif (-yhat - c) / sv > norm.ppf(Q_IN):
                    self.pos_side, self.pos_bar = -SIZE, i
            else:                                                      # in -> maybe stay
                held = i - self.pos_bar
                stay = (((yhat - c) / sv > norm.ppf(Q_OUT)) if self.pos_side > 0
                        else ((-yhat - c) / sv > norm.ppf(Q_OUT)))""",
    """            if self.pos_side == 0.0:                                   # flat -> maybe enter
                if (yhat - c) / sv > norm.ppf(self.q_in):
                    self.pos_side, self.pos_bar = +SIZE, i
                elif (-yhat - c) / sv > norm.ppf(self.q_in):
                    self.pos_side, self.pos_bar = -SIZE, i
            else:                                                      # in -> maybe stay
                held = i - self.pos_bar
                stay = (((yhat - c) / sv > norm.ppf(self.q_out)) if self.pos_side > 0
                        else ((-yhat - c) / sv > norm.ppf(self.q_out)))""")

s = s.replace(
    """    def __repr__(self):
        return (f"CrowdFadeStrategy(HF={HF}, Q_IN={Q_IN}, Q_OUT={Q_OUT}, MAXH={MAXH}, "
                f"LAMBDA={LAMBDA}, MIN_OBS={MIN_OBS}, SIZE={SIZE})")""",
    """    def __repr__(self):
        return (f"CrowdFadeStrategy(HF={HF}, q_in={self.q_in}, q_out={self.q_out}, MAXH={MAXH}, "
                f"LAMBDA={LAMBDA}, MIN_OBS={MIN_OBS}, SIZE={SIZE})")""")

open(p, "w", encoding="utf-8").write(s)
ast.parse(open(p, encoding="utf-8").read())
print("q_in/q_out are now per-instance -> SYNTAX OK")
