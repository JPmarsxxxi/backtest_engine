"""One-off: make cells 1/2/3 share ONE spread source (user decision (b), 2026-09-06).

Before: cell 2 assumed plain $1.00/price; cell 3 charged $1.00/price x widening. Reconciliation
showed up to 0.83 bp of disagreement in the widening tail — the strategy deciding against one bill
and paying another. After: cell 1 attaches `half_bp` as a panel feature; the strategy reads it for
its threshold and RealizedSpread(field="half_bp") charges the same numbers.
"""
import ast

Q3 = '"' * 3

# ------------------------------------------------------------------ CELL 1
p1 = "nb_cell_01.py"
s1 = open(p1, encoding="utf-8").read()

s1 = s1.replace(
    """# --- drop the declared embargo ----------------------------------------------------------------------
keep = ~((close.index >= EMB0) & (close.index <= EMB1))
close, z7, ratio_h = close[keep], z7[keep], ratio_h[keep]

prices = close.to_frame(ASSET)
feat_z = z7.to_frame(ASSET)""",
    """# --- spread as a PANEL FEATURE — ONE source of truth ------------------------------------------------
# Restructured (user, 2026-09-06). Previously cell 2 assumed plain $1.00/price while cell 3 charged
# $1.00/price x widening; the reconciliation showed up to 0.83 bp of disagreement in the widening
# tail. Now both the STRATEGY (its entry threshold) and the ENGINE (RealizedSpread(field="half_bp"))
# read this one frame, so the bill the strategy decides against IS the bill it pays.
#   FTMO LEVEL   fixed $1.00 -> 0.5*1.00/price*1e4 bp per leg
#   x SHAPE      measured Binance half-spread / its median (real quotes, used only for its SHAPE)
SPREAD_USD = 1.00
_hs = pd.read_parquet(os.path.join(DATA, "btc_hist_halfspread_hourly.parquet"))["half_bp"]
_hs = _hs.reindex(_hs.index.union(close.index)).ffill().reindex(close.index)
SHAPE = (_hs / float(_hs.median())).clip(0.2, 12.0).ffill().fillna(1.0)
half_bp = (0.5 * SPREAD_USD / close * 1e4) * SHAPE

# --- drop the declared embargo ----------------------------------------------------------------------
keep = ~((close.index >= EMB0) & (close.index <= EMB1))
close, z7, ratio_h, half_bp, SHAPE = (close[keep], z7[keep], ratio_h[keep],
                                      half_bp[keep], SHAPE[keep])

prices = close.to_frame(ASSET)
feat_z = z7.to_frame(ASSET)
feat_sp = half_bp.to_frame(ASSET)""")

s1 = s1.replace(
    """assert prices.index.equals(feat_z.index) and list(prices.columns) == list(feat_z.columns)

panel = DataPanel(
    prices=prices,
    features={"retail_z": feat_z},
    specs={"prices": FieldSpec(lag=0),                       # adjusted close, knowable at the bar
           "retail_z": FieldSpec(lag=1)},                    # ONE HOURLY BAR of PIT decision lag
    check_outliers=True,
)""",
    """assert prices.index.equals(feat_z.index) and list(prices.columns) == list(feat_z.columns)
assert prices.index.equals(feat_sp.index) and list(prices.columns) == list(feat_sp.columns)

panel = DataPanel(
    prices=prices,
    features={"retail_z": feat_z, "half_bp": feat_sp},
    specs={"prices": FieldSpec(lag=0),                       # adjusted close, knowable at the bar
           "retail_z": FieldSpec(lag=1),                     # ONE HOURLY BAR of PIT decision lag
           "half_bp": FieldSpec(lag=0)},                     # the quote at t IS knowable at t
    check_outliers=True,
)""")

s1 = s1.replace(
    '''print(f"  z7      mean {np.nanmean(feat_z[ASSET]):+.4f}  sd {np.nanstd(feat_z[ASSET]):.4f}"''',
    '''print(f"  half_bp NaN {int(feat_sp[ASSET].isna().sum()):>6}   "
      f"median {feat_sp[ASSET].median():.4f} bp/leg -> round trip {2*feat_sp[ASSET].median():.4f} bp")
print(f"  z7      mean {np.nanmean(feat_z[ASSET]):+.4f}  sd {np.nanstd(feat_z[ASSET]):.4f}"''')

open(p1, "w", encoding="utf-8").write(s1)

# ------------------------------------------------------------------ CELL 2
p2 = "nb_cell_02.py"
s2 = open(p2, encoding="utf-8").read()

old_cost = """COMM_BP = 6.50          # round trip, fixed by contract
SWAP_BP = 8.22          # per rollover crossed
SPREAD_USD = 1.00       # FTMO BTCUSD quoted spread, in DOLLARS - a moving bp cost


def cost_bp(price, hours, entry_ts):
    """ + Q3 + """Round-trip cost estimate in bp for a `hours`-long hold entered at entry_ts.
    Mirrors SPEC.md. CELL 3 MUST CHECK THIS AGAINST THE ENGINE'S CostModel.""" + Q3 + """
    spread = 2.0 * (0.5 * SPREAD_USD / price * 1e4)"""

new_cost = """COMM_BP = 6.50          # round trip, fixed by contract
SWAP_BP = 8.22          # per rollover crossed


def cost_bp(half_bp_now, hours, entry_ts):
    """ + Q3 + """Round-trip cost estimate in bp for a `hours`-long hold entered at entry_ts.

    RESTRUCTURED (user, 2026-09-06): the half-spread is now READ FROM THE PANEL FEATURE the engine
    charges against, not recomputed from price. Previously this assumed plain $1.00/price while the
    engine charged $1.00/price x widening — up to 0.83 bp of disagreement in the widening tail, i.e.
    the strategy deciding against one bill and paying another. Now there is ONE source.""" + Q3 + """
    spread = 2.0 * half_bp_now"""

assert old_cost in s2, "cell 2 cost_bp block not found"
s2 = s2.replace(old_cost, new_cost)

s2 = s2.replace(
    """    def __init__(self, asset, feature="retail_z"):
        self.asset = asset
        self.feature = feature
        self.reset()""",
    """    def __init__(self, asset, feature="retail_z", spread_field="half_bp"):
        self.asset = asset
        self.feature = feature
        self.spread_field = spread_field
        self.reset()""")

s2 = s2.replace("        self._px, self._fz, self._ts = [], [], []",
                "        self._px, self._fz, self._sp, self._ts = [], [], [], []")

s2 = s2.replace("""    def required_data(self):
        return [self.feature]""",
                """    def required_data(self):
        return [self.feature, self.spread_field]""")

s2 = s2.replace(
    """        self._fz.append(float(data.feature(self.feature)[self.asset].iloc[-1]))
        self._ts.append(t)""",
    """        self._fz.append(float(data.feature(self.feature)[self.asset].iloc[-1]))
        self._sp.append(float(data.feature(self.spread_field)[self.asset].iloc[-1]))
        self._ts.append(t)""")

s2 = s2.replace("            c = cost_bp(self._px[i], HF, t)",
                "            c = cost_bp(self._sp[i], HF, t)   # <-- the SAME half-spread the engine charges")

open(p2, "w", encoding="utf-8").write(s2)

# ------------------------------------------------------------------ CELL 3
p3 = "nb_cell_03.py"
s3 = open(p3, encoding="utf-8").read()

s3 = s3.replace(
    """# --- spread: FTMO level x measured Binance shape ----------------------------------------------------
_hs = pd.read_parquet(os.path.join(DATA, "btc_hist_halfspread_hourly.parquet"))["half_bp"]
_hs = _hs.reindex(_hs.index.union(prices.index)).ffill().reindex(prices.index)
SHAPE = (_hs / float(_hs.median())).clip(0.2, 12.0).ffill().fillna(1.0)

ftmo_half_bp = (0.5 * SPREAD_USD / prices[ASSET] * 1e4)          # FTMO's $1.00, in bp, per leg
half_bp_frame = (ftmo_half_bp * SHAPE).to_frame(ASSET)""",
    """# --- spread: read the PANEL FEATURE built in cell 1 — ONE source of truth ---------------------------
# RESTRUCTURED (user, 2026-09-06). The frame is no longer built here. Cell 1 attaches it to the panel
# and BOTH the strategy's entry threshold and this cost model read the same feature.
ftmo_half_bp = (0.5 * SPREAD_USD / prices[ASSET] * 1e4)          # FTMO's $1.00 alone, for the plot
half_bp_frame = feat_sp""")

s3 = s3.replace("    RealizedSpread(half_bps=half_bp_frame),",
                '    RealizedSpread(field="half_bp"),        # reads the panel feature, PIT via the view')
s3 = s3.replace('("spread", RealizedSpread(half_bps=half_bp_frame))]:',
                '("spread", RealizedSpread(field="half_bp"))]:')
s3 = s3.replace("    _assumed = cost_bp(float(prices[ASSET].iloc[_i]), HF, _t)",
                "    _assumed = cost_bp(float(feat_sp[ASSET].iloc[_i]), HF, _t)")

open(p3, "w", encoding="utf-8").write(s3)

for f in (p1, p2, p3):
    ast.parse(open(f, encoding="utf-8").read())
print("cells 1, 2, 3 restructured -> SYNTAX OK on all three")
