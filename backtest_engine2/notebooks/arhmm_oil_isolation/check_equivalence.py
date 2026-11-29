"""Integrity check: feed the SINGLE-PATH split through the CPCV code path.

If _run_one_split (the CPCV per-split runner) and Engine.run (single path) agree
on the same train/test split, the multipath machinery is not mishandling costs,
capital or accounting - and every CPCV/single-path difference is split geometry.
"""
import sys, pandas as pd, numpy as np
from pathlib import Path
NB = Path(__file__).resolve().parent
for p in (r"C:\Users\User\backtest_engine\backtest_engine2", r"C:\Users\User\backtest_engine", str(NB)):
    if p not in sys.path: sys.path.insert(0, p)
from arms import Arm0_Baseline
from run_arms import panel, train_dates, test_dates, HALF_BPS, CAPITAL, make
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine
from backtest.engine.multi_path import _run_one_split
from backtest.metrics import compute_metrics

costs = CompositeCostModel([Spread(half_bps=HALF_BPS)]); liq = LiquidityCap(0.10, 20)
ANN = 234

# --- A: single-path Engine.run, exactly as run_arms.py does it
sA = make(Arm0_Baseline)
rA = Engine(panel, sA, costs=costs, liquidity=liq, initial_capital=CAPITAL).run(
    train_dates=train_dates, test_dates=test_dates)
mA = compute_metrics(rA.returns.dropna(), rA.equity_curve, ann_factor=ANN)

# --- B: same split, but through the CPCV per-split runner
retB, resB = _run_one_split(panel, make(Arm0_Baseline), costs, liq, CAPITAL, 0.0, 0.0,
                            train_dates, test_dates, False)
eqB = (1.0 + retB.fillna(0.0)).cumprod() * CAPITAL
mB = compute_metrics(retB.dropna(), eqB, ann_factor=ANN)

print(f"{'metric':<20}{'A: Engine.run':>18}{'B: CPCV runner':>18}{'diff':>14}")
print("-" * 70)
for k in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown", "n_obs"):
    a, b = float(getattr(mA, k)), float(getattr(mB, k))
    print(f"{k:<20}{a:>18.6f}{b:>18.6f}{b-a:>14.2e}")
ca = float(rA.costs.sum()) if hasattr(rA.costs, "sum") else float(rA.costs)
cb = sum(float(r.costs.sum()) for r in resB)
print(f"{'total costs':<20}{ca:>18.2f}{cb:>18.2f}{cb-ca:>14.2e}")
print(f"{'unfilled USD':<20}{float(rA.unfilled.abs().sum().sum()):>18.2f}"
      f"{sum(float(r.unfilled.abs().sum().sum()) for r in resB):>18.2f}")
print(f"\nreturns identical: {np.allclose(rA.returns.dropna().values, retB.dropna().values, atol=1e-12)}")
print(f"segments in this split: {len(resB)}")
