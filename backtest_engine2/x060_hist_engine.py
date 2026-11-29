"""#060 - the fixed-hold rule on 2017-2026, THROUGH THE ENGINE, year by year.

Everything about the rule was chosen on 2025-26: the 60-bar hold, the 90/60 bands, the dodge. There
is no FTMO-priced data left to check it on, so this runs it on years where none of those choices
were made.

USES THE ENGINE, not a hand-rolled loop. Same Strategy class, same DataPanel, same one-position-at-
a-time enforcement (which is what turned 15,708 triggers into 4,862 trades and which every earlier
script of mine got wrong), same tripwire.

THREE DIFFERENCES FROM THE MAIN RUN, all stated rather than hidden:
  PRICES are Binance trade prints, not FTMO mids. Trade prints carry Roll bounce (data-hygiene:
    "any short-horizon reversion edge measured on trade prints is suspect"). Ours is a CONTINUATION
    bet, so bounce works AGAINST it - the result is conservative, not flattered.
  SPREAD is assumed constant. x059's OHLC estimator needed a 76x rescale to match the measured FTMO
    level, which means it was reading volatility rather than spread, so it is not used. Instead:
    a constant, swept at 1x / 2x / 3x / 5x, so the question becomes "how wrong would the cost have
    to be to matter" rather than "here is a cost I cannot measure".
  VENUE is Binance, not the CFD. Basis correlation was measured at +0.96 on the overlap year.
"""
import sys, glob, os, time
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")
import numpy as np, pandas as pd
from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.costs import Spread, Commission, CompositeCostModel
from backtest.engine import Engine

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SYM, CAP, HOLD = "BTC", 100_000.0, 60
HALF_BASE = 0.0662                      # measured FTMO half-spread
COMM_BPS = 0.25 / CAP * 1e4             # $0.25/deal at book size

# MEMORY: the first attempt loaded all 4.7M rows at once and was killed silently (no traceback -
# a Windows OOM, not a Python error). Load only the two years a given iteration needs, then free.
import gc
ALLF = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
         if os.path.getsize(x) > 2000]
        + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
           if os.path.getsize(x) > 2000])
print(f"{len(ALLF)} source files", flush=True)

def load_years(y0, y1):
    """only files whose name carries a year in [y0, y1]"""
    keep = []
    for x in ALLF:
        b = os.path.basename(x)
        try: yy = int(b[:4])
        except ValueError: continue
        if y0 <= yy <= y1: keep.append(x)
    if not keep: return None
    d = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                   for x in keep]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    return d[(d.buy_vol + d.sell_vol) > 0]


class FlowFixedHold(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)
    def __init__(self, hold=HOLD, size=1.0):
        self.hold, self.size = hold, size
        self._side, self._age, self._last_t = 0.0, 0, None
    def __repr__(self): return f"FlowFixedHold(hold={self.hold}, size={self.size})"
    def required_data(self): return {"prices": None, "imb": None, "hi": None}
    def fit(self, data):
        self._side, self._age, self._last_t = 0.0, 0, None
    def generate_weights(self, data, t):
        if self._last_t is not None and t <= self._last_t:
            raise RuntimeError("out of order")
        self._last_t = t
        if self._side != 0.0:
            self._age += 1
            if self._age >= self.hold: self._side, self._age = 0.0, 0
        else:
            v = float(data.feature("imb")[SYM].iloc[-1])
            h = float(data.feature("hi")[SYM].iloc[-1])
            if np.isfinite(h) and abs(v) >= h:
                a0 = t.tz_convert("Europe/Athens")
                a1 = (t + pd.Timedelta(minutes=self.hold)).tz_convert("Europe/Athens")
                if a0.date() == a1.date():
                    self._side, self._age = float(np.sign(v)), 0
        return pd.Series({SYM: self._side * self.size}).reindex(data.assets).fillna(0.0)


rows = []
for yr in range(2018, 2027):
    d = load_years(yr - 1, yr)                                     # prior year = band warm-up
    if d is None or len(d) < 200_000:
        print(f"{yr}: thin ({len(d):,} min), skipped", flush=True); continue
    sv, tv = (d.buy_vol - d.sell_vol), (d.buy_vol + d.sell_vol).replace(0, np.nan)
    imb = (sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum())
    a_ = imb.abs().values
    dc = pd.factorize(pd.DatetimeIndex(d.index).floor("D"))[0]
    hiv = np.full(len(d), np.nan)
    for dd in range(30, dc.max() + 1):
        pr = a_[dc < dd]; pr = pr[np.isfinite(pr)]
        if len(pr) < 1000: continue
        hiv[dc == dd] = np.quantile(pr, 0.90)
    prices = pd.DataFrame({SYM: d.close.values}, index=d.index)
    panel = DataPanel(prices, features={"imb": pd.DataFrame({SYM: imb.values}, index=d.index),
                                        "hi": pd.DataFrame({SYM: hiv}, index=d.index)},
                      specs={"imb": FieldSpec(lag=1, missing="value", fill_value=0.0),
                             "hi": FieldSpec(lag=0, missing="ffill")},
                      check_outliers=False)
    start = d.index[(d.index.year == yr)][0]
    for mult in (1, 2, 3, 5):
        costs = CompositeCostModel([Spread(half_bps=HALF_BASE * mult),
                                    Commission(bps=COMM_BPS)])
        t0 = time.time()
        r = Engine(panel, FlowFixedHold(), costs=costs,
                   liquidity=None, initial_capital=CAP).run(start=start)
        w = r.weights[SYM]; s_ = np.sign(w.values)
        seg = np.cumsum(np.r_[True, s_[1:] != s_[:-1]]) - 1
        nrt = pd.Series(seg[s_ != 0]).nunique()
        eqd = r.equity_curve.resample("1D").last().dropna().pct_change().dropna()
        rows.append(dict(year=yr, mult=mult, n=nrt,
                         bp=r.pnl.sum()/max(nrt,1)/CAP*1e4,
                         ret=r.pnl.sum()/CAP,
                         ir=eqd.mean()/eqd.std()*np.sqrt(256) if eqd.std() > 0 else np.nan,
                         dd=((r.equity_curve - r.equity_curve.cummax())/CAP).min(),
                         secs=time.time()-t0))
        print(f"  {yr} x{mult}: {nrt:,} trades, {rows[-1]['bp']:+.3f} bp, "
              f"ret {rows[-1]['ret']:+.1%}, IR {rows[-1]['ir']:.2f}, "
              f"dd {rows[-1]['dd']:.1%}  ({rows[-1]['secs']:.0f}s)", flush=True)
    pd.DataFrame(rows).to_parquet(os.path.join(D, "_x060_hist_results.parquet"))
    del d, panel, prices, imb, a_, hiv
    gc.collect()
print("\nDONE")
