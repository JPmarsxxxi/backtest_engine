"""Where did the baseline's Sharpe 1.221 actually come from?

The baseline cannot label regimes (it sits in regime 0 for 100% of bars), so we
label each day two independent ways and score the BASELINE's returns on each:
  A) the fixed model's (arm 5) regime call  -- model-based label
  B) trailing 20d realised spread volatility terciles -- model-free label
Labels are taken from t-1 so the split is point-in-time honest.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

NB = Path(__file__).resolve().parent
for p in (r"C:\Users\User\backtest_engine\backtest_engine2",
          r"C:\Users\User\backtest_engine", str(NB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arms import Arm0_Baseline, Arm5_SwitchingVar
from run_arms import panel, train_dates, test_dates, HALF_BPS, CAPITAL, make, prices
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine

ANN = 252.0
T_B = pd.Timestamp("2022-07-01")


def run(cls, trace=False):
    if trace:
        base = cls
        class Traced(base):
            def generate_weights(self, data, t):
                pre = int(np.argmax(self._filt)) if self._filt is not None else -1
                self._rows.append({"date": t, "regime": pre})
                return super().generate_weights(data, t)
        cls = Traced
    s = make(cls)
    s._rows = []
    eng = Engine(panel, s, costs=CompositeCostModel([Spread(half_bps=HALF_BPS)]),
                 liquidity=LiquidityCap(cap_pct=0.10, adv_lookback=20),
                 initial_capital=CAPITAL)
    res = eng.run(train_dates=train_dates, test_dates=test_dates)
    return s, res


def stats(r):
    r = r.dropna()
    if len(r) < 2 or r.std() == 0:
        return dict(n=len(r), sharpe=np.nan, ann_ret=np.nan, ann_vol=np.nan, total=np.nan)
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    return dict(n=int(len(r)), sharpe=float(r.mean() / r.std() * np.sqrt(ANN)),
                ann_ret=float(r.mean() * ANN), ann_vol=float(r.std() * np.sqrt(ANN)),
                total=float(eq.iloc[-1] - 1), maxdd=dd,
                hit=float((r[r != 0] > 0).mean()) if (r != 0).any() else np.nan)


print("running baseline …", flush=True)
s0, res0 = run(Arm0_Baseline)
r0 = res0.returns.dropna()
r0 = r0.loc[r0.index >= T_B]

print("running fixed model for its regime labels …", flush=True)
s5, res5 = run(Arm5_SwitchingVar, trace=True)
lab = pd.DataFrame(s5._rows).set_index("date")["regime"]
lab = lab.reindex(r0.index).shift(1)          # PIT: yesterday's regime call

print("\n" + "=" * 78)
print("BASELINE (Sharpe 1.221) RETURNS SPLIT BY THE FIXED MODEL'S REGIME CALL")
print("=" * 78)
print(f"{'label':<22}{'days':>6}{'Sharpe':>9}{'ann ret':>10}{'ann vol':>10}{'total':>10}{'maxDD':>9}")
for name, mask in (("regime 0 (calm)", lab == 0), ("regime 1 (turbulent)", lab == 1)):
    st = stats(r0[mask.fillna(False)])
    print(f"{name:<22}{st['n']:>6}{st['sharpe']:>9.3f}{st['ann_ret']:>10.2%}"
          f"{st['ann_vol']:>10.2%}{st['total']:>10.2%}{st.get('maxdd',np.nan):>9.2%}")
st = stats(r0)
print(f"{'ALL':<22}{st['n']:>6}{st['sharpe']:>9.3f}{st['ann_ret']:>10.2%}"
      f"{st['ann_vol']:>10.2%}{st['total']:>10.2%}{st['maxdd']:>9.2%}")

# ---- model-free cross-check: trailing spread volatility terciles ----------
lam0, lamB, lamS, lamW = s0._lam
S = (lam0 + lamB * prices["BZ=F"] + lamS * prices["SHANGHAI_CRUDE_FUTURES"]
     + lamW * prices["CL=F"]).dropna()
vol20 = S.diff().rolling(20).std().shift(1)          # PIT
v = vol20.reindex(r0.index)
q1, q2 = v.quantile(1 / 3), v.quantile(2 / 3)
print("\n" + "=" * 78)
print("SAME RETURNS SPLIT BY TRAILING 20d SPREAD VOLATILITY (model-free)")
print("=" * 78)
print(f"{'label':<22}{'days':>6}{'Sharpe':>9}{'ann ret':>10}{'ann vol':>10}{'total':>10}{'maxDD':>9}")
for name, mask in (("calm tercile", v <= q1),
                   ("middle tercile", (v > q1) & (v <= q2)),
                   ("turbulent tercile", v > q2)):
    st = stats(r0[mask.fillna(False)])
    print(f"{name:<22}{st['n']:>6}{st['sharpe']:>9.3f}{st['ann_ret']:>10.2%}"
          f"{st['ann_vol']:>10.2%}{st['total']:>10.2%}{st.get('maxdd',np.nan):>9.2%}")

# ---- year by year --------------------------------------------------------
print("\n" + "=" * 78)
print("BASELINE YEAR BY YEAR")
print("=" * 78)
print(f"{'year':<8}{'days':>6}{'Sharpe':>9}{'ann ret':>10}{'total':>10}{'maxDD':>9}")
for y, g in r0.groupby(r0.index.year):
    st = stats(g)
    print(f"{y:<8}{st['n']:>6}{st['sharpe']:>9.3f}{st['ann_ret']:>10.2%}"
          f"{st['total']:>10.2%}{st['maxdd']:>9.2%}")

# ---- concentration -------------------------------------------------------
top = r0.nlargest(5)
print(f"\ntop 5 days sum {top.sum():+.4f} vs total sum {r0.sum():+.4f} "
      f"= {top.sum()/r0.sum():.1%} of the return sum")
print("top 5:", {str(d.date()): round(float(x), 4) for d, x in top.items()})
