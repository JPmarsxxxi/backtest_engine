"""Follow-ups: (a) combined arms, (b) the Johansen rank discrepancy daily vs weekly."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen

ROOT = Path(r"C:\Users\User\backtest_engine\backtest_engine2")
NB = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), str(NB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backtest.data import DataPanel, FieldSpec
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine
from backtest.metrics import compute_metrics
from backtest.risk.config import RiskConfig

from arms import Arm1_Weekly, Arm5_SwitchingVar, COLS
from run_arms import panel, train_dates, test_dates, HALF_BPS, CAPITAL, make, run_one, prices, T_B


# ---- (b) rank test: daily vs weekly, both k_ar_diff readings -------------
print("=" * 70)
print("JOHANSEN RANK — train window only (< 2022-07-01)")
print("=" * 70)
train_px = prices.loc[prices.index < T_B, COLS].astype(float).dropna()
weekly = train_px.resample("W-FRI").last().dropna()
for freq, Y in (("daily", train_px), ("weekly", weekly)):
    for k in (1, 2):
        j = coint_johansen(Y.values, det_order=0, k_ar_diff=k)
        rank = 0
        for r in range(len(j.lr1)):
            if j.lr1[r] > j.cvt[r, 1]:
                rank = r + 1
            else:
                break
        print(f"  {freq:7s} n={len(Y):5d} k_ar_diff={k}  rank={rank}  "
              f"trace={np.round(j.lr1,2)}  cv95={np.round(j.cvt[:,1],2)}")


# ---- (a) combined arms ---------------------------------------------------
class WeeklyPlusVar(Arm5_SwitchingVar):
    """weekly Johansen + regime-dependent variance"""
    ARM = "6_weekly+switchvar"
    _fit_lambda = Arm1_Weekly._fit_lambda


print("\n" + "=" * 70)
print("COMBINED ARMS")
print("=" * 70)
out = []
specs = [
    ("6_weekly+switchvar", WeeklyPlusVar, None,
     "weekly Johansen + regime-dependent variance"),
    ("7_switchvar+noclip", Arm5_SwitchingVar, RiskConfig(max_position=None, max_gross=1.0, max_net=1.0),
     "regime-dependent variance + no position clip"),
    ("8_all_three", WeeklyPlusVar, RiskConfig(max_position=None, max_gross=1.0, max_net=1.0),
     "weekly Johansen + regime-dependent variance + no position clip"),
]
for label, cls, risk, note in specs:
    print(f"\n=== {label} ===", flush=True)
    try:
        s = make(cls)
        if risk is not None:
            s.risk = risk
        r = run_one(label, s, note)
        print(f"  sharpe={r['sharpe']:.4f}  ret={r['ann_return']:.4f}  vol={r['ann_vol']:.4f} "
              f"  maxpos={r['max_position_weight']:.3f}  bars_in_pos={r['bars_in_position']}", flush=True)
        if r["raw_alpha"]:
            print(f"  raw alpha (pre-clip): {np.round(r['raw_alpha'],5)}", flush=True)
        out.append(r)
    except Exception as e:
        import traceback; traceback.print_exc()
        out.append({"arm": label, "error": str(e)})

(NB / "combined_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\n" + pd.DataFrame([{k: r.get(k) for k in
      ("arm", "sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown",
       "turnover", "bars_in_position")} for r in out]).to_string(index=False))
