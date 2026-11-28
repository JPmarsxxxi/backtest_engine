"""Run each isolation arm and record its metrics. One change per arm."""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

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

from arms import ARMS, Arm0_Baseline

HALF_BPS = {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71}
T_B = pd.Timestamp("2022-07-01")
CAPITAL = 1_000_000.0

prices = pd.read_parquet(NB / "prices.parquet")
volume = pd.read_parquet(NB / "volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)

panel = DataPanel(
    prices, volume=volume,
    specs={"prices": FieldSpec(lag=0, missing="drop"),
           "volume": FieldSpec(lag=0, missing="drop")},
    check_outliers=True,
)
train_dates = panel.dates[panel.dates < T_B]
test_dates = panel.dates[panel.dates >= T_B]


def make(cls):
    return cls(T=1.0, r=0.01, N_volterra=500, bandwidth_alpha=0.20, m_em=10,
               N_regimes=2, ols_init_points=20, var_lags=2, t_B="2022-07-01")


def run_one(label, strat, note):
    t0 = time.time()
    costs = CompositeCostModel([Spread(half_bps=HALF_BPS)])
    liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)
    eng = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=CAPITAL)
    result = eng.run(train_dates=train_dates, test_dates=test_dates)
    rets = result.returns.dropna()
    m = compute_metrics(rets, equity=result.equity_curve,
                        trades=getattr(result, "trades", None),
                        costs=result.costs if hasattr(result, "costs") else None)
    W = result.weights
    inpos = W[W.abs().sum(axis=1) > 1e-12]
    out = {
        "arm": label,
        "change": note,
        "sharpe": float(m.sharpe),
        "ann_return": float(m.ann_return),
        "ann_vol": float(m.ann_vol),
        "total_return": float(m.total_return),
        "max_drawdown": float(m.max_drawdown),
        "psr": float(m.psr),
        "turnover": float(m.turnover) if m.turnover == m.turnover else None,
        "total_costs": float(m.total_costs) if m.total_costs == m.total_costs else None,
        "n_obs": int(m.n_obs),
        "max_position_weight": float(W.abs().max().max()),
        "mean_gross_in_position": float(inpos.abs().sum(axis=1).mean()) if len(inpos) else 0.0,
        "bars_in_position": int(len(inpos)),
        "unfilled_usd": float(result.unfilled.abs().sum().sum()) if hasattr(result, "unfilled") else None,
        "risk_max_position": strat.risk.max_position,
        "lambda": [float(x) for x in strat._lam] if getattr(strat, "_lam", None) else None,
        "ar_regimes": [[float(x) for x in r] for r in strat._ar] if getattr(strat, "_ar", None) else None,
        "raw_alpha": getattr(strat, "_raw_alpha", None),
        "johansen_rank": getattr(strat, "_rank", None),
        "johansen_trace": getattr(strat, "_trace", None),
        "johansen_cv95": getattr(strat, "_cv95", None),
        "n_boundary_solves": len(strat._boundary_cache),
        "elapsed_s": time.time() - t0,
    }
    return out


results = []
for cls in ARMS:
    label = cls.ARM
    note = (cls.__doc__ or "").strip().split("\n")[0]
    print(f"\n=== ARM {label} ===", flush=True)
    try:
        r = run_one(label, make(cls), note)
        print(f"  sharpe={r['sharpe']:.4f}  ret={r['ann_return']:.4f}  vol={r['ann_vol']:.4f} "
              f"  maxpos={r['max_position_weight']:.3f}  gross={r['mean_gross_in_position']:.3f} "
              f"  bars_in_pos={r['bars_in_position']}  ({r['elapsed_s']:.0f}s)", flush=True)
        if r["raw_alpha"]:
            print(f"  raw alpha (pre-clip): {r['raw_alpha']}", flush=True)
        if r["johansen_rank"] is not None:
            print(f"  johansen rank={r['johansen_rank']} trace={np.round(r['johansen_trace'],2)} "
                  f"cv95={np.round(r['johansen_cv95'],2)}", flush=True)
        results.append(r)
    except Exception as e:
        print(f"  FAILED: {e}", flush=True)
        traceback.print_exc()
        results.append({"arm": label, "change": note, "error": str(e)})

# --- Arm 4: config-only change, baseline strategy with the position clip removed
print("\n=== ARM 4_no_position_clip ===", flush=True)
try:
    s = make(Arm0_Baseline)
    s.risk = RiskConfig(max_position=None, max_gross=1.0, max_net=1.0)
    r = run_one("4_no_position_clip",
                s, "RiskConfig.max_position 0.20 -> None (stop squashing the hedge ratio)")
    print(f"  sharpe={r['sharpe']:.4f}  ret={r['ann_return']:.4f}  vol={r['ann_vol']:.4f} "
          f"  maxpos={r['max_position_weight']:.3f}  gross={r['mean_gross_in_position']:.3f} "
          f"  bars_in_pos={r['bars_in_position']}  ({r['elapsed_s']:.0f}s)", flush=True)
    results.append(r)
except Exception as e:
    print(f"  FAILED: {e}", flush=True)
    traceback.print_exc()
    results.append({"arm": "4_no_position_clip", "error": str(e)})

(NB / "isolation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\n\n================ SUMMARY ================")
df = pd.DataFrame([{k: r.get(k) for k in
                    ("arm", "sharpe", "ann_return", "ann_vol", "total_return",
                     "max_drawdown", "turnover", "total_costs", "bars_in_position",
                     "mean_gross_in_position")} for r in results])
print(df.to_string(index=False))
print("\nwrote isolation_results.json")
