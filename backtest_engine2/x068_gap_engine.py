"""#068 - the GAP-ONLY strategy through the engine. Seal respected (FTMO < 2026-05-01).

x067 hand-rolled: gap-only at threshold 4.0 gave +36.266bp/trade, t 175.5, 94.4% win, from 36,300
trades out of 355,309 minutes. That is ~7 concurrent positions - you would be entering every minute
a wide gap persists. The same overlap fallacy the engine already corrected once, when 15,708
triggers became 4,862 takeable trades.

The engine enforces max_position=1.0, so it takes the FIRST minute of each wide-gap episode and
ignores the rest until the timer expires. That is the implementable number.

STRATEGY: when the PIT-detrended FTMO-minus-Binance gap exceeds a threshold, take the side that
closes it, hold 60 bars, skip rollover crossers. No flow signal at all - x067 showed it redundant.
Costs: measured per-bar FTMO half-spread + the FX-anchored commission, same as Cell 3.
"""
import sys, glob, os, time
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")
import numpy as np, pandas as pd
from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.costs import RealizedSpread, Commission, CompositeCostModel
from backtest.engine import Engine

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SEAL = pd.Timestamp("2026-05-01", tz="UTC")
SYM, CAP, HOLD = "BTCUSD", 100_000.0, 60

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close"]) for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fm[["bid","ask","mid"]], how="inner").dropna()
J = J[J.index < SEAL]
n = len(J)
gap = (J["mid"]/J.close - 1)*1e4
gd = (gap - gap.rolling(1440, min_periods=200).mean())          # PIT, backward only
print(f"discovery {n:,} min  {J.index.min().date()} -> {J.index.max().date()}")
print(f"detrended gap: sd {gd.std():.2f} bp, |gd|>=4 on {(gd.abs()>=4).mean():.1%} of minutes\n")

prices = pd.DataFrame({SYM: J["mid"].values}, index=J.index)
half = pd.DataFrame({SYM: ((J.ask-J.bid)/J["mid"]*1e4/2).values}, index=J.index)
panel = DataPanel(prices, features={"gd": pd.DataFrame({SYM: gd.values}, index=J.index)},
                  specs={"gd": FieldSpec(lag=1, missing="value", fill_value=0.0)},
                  check_outliers=False)
costs = CompositeCostModel([RealizedSpread(half_bps=half),
                            Commission(bps=0.25/CAP*1e4)])


class GapConvergence(Strategy):
    """When FTMO's quote is detrended-away from Binance by >= thr, take the side that closes it."""
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)
    def __init__(self, thr=4.0, hold=HOLD):
        self.thr, self.hold = thr, hold
        self._side, self._age, self._last = 0.0, 0, None
    def __repr__(self): return f"GapConvergence(thr={self.thr}, hold={self.hold})"
    def required_data(self): return {"prices": None, "gd": None}
    def fit(self, data): self._side, self._age, self._last = 0.0, 0, None
    def generate_weights(self, data, t):
        if self._last is not None and t <= self._last: raise RuntimeError("out of order")
        self._last = t
        if self._side != 0.0:
            self._age += 1
            if self._age >= self.hold: self._side, self._age = 0.0, 0
        else:
            g = float(data.feature("gd")[SYM].iloc[-1])
            if np.isfinite(g) and abs(g) >= self.thr:
                a0 = t.tz_convert("Europe/Athens")
                a1 = (t + pd.Timedelta(minutes=self.hold)).tz_convert("Europe/Athens")
                if a0.date() == a1.date():
                    self._side, self._age = -float(np.sign(g)), 0   # close the gap
        return pd.Series({SYM: self._side}).reindex(data.assets).fillna(0.0)


print(f"  {'thr':>5}{'trades':>8}{'net bp/rt':>11}{'gross':>9}{'ret':>9}{'IR':>7}"
      f"{'maxDD':>9}{'win mo':>8}{'secs':>7}")
print("-"*75)
for thr in (1.0, 2.0, 4.0):
    t0 = time.time()
    r = Engine(panel, GapConvergence(thr=thr), costs=costs,
               liquidity=None, initial_capital=CAP).run(start=J.index[1441])
    w = r.weights[SYM]; s_ = np.sign(w.values)
    seg = np.cumsum(np.r_[True, s_[1:] != s_[:-1]]) - 1
    nrt = max(pd.Series(seg[s_ != 0]).nunique(), 1)
    eqd = r.equity_curve.resample("1D").last().dropna().pct_change().dropna()
    mo = eqd.groupby(eqd.index.to_period("M")).apply(lambda s: (1+s).prod()-1)
    print(f"  {thr:>5.1f}{nrt:>8,}{r.pnl.sum()/nrt/CAP*1e4:>11.3f}"
          f"{r.gross_pnl.sum()/nrt/CAP*1e4:>9.3f}{r.pnl.sum()/CAP:>8.1%}"
          f"{eqd.mean()/eqd.std()*np.sqrt(256):>7.2f}"
          f"{((r.equity_curve-r.equity_curve.cummax())/CAP).min():>8.1%}"
          f"{int((mo>0).sum())}/{len(mo)}{time.time()-t0:>7.0f}")
print("\nhand-rolled x067 said +36.266 bp at thr=4.0 on 36,300 overlapping trades.")
