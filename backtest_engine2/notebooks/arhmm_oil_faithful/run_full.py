"""End-to-end faithful backtest for arhmm-oil-spread-ou-optimal-exit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\User\backtest_engine\backtest_engine2")
NB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(NB))

from backtest.data import DataPanel, FieldSpec
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine
from backtest.metrics import compute_metrics
from backtest.selection.dsr import dsr

from faithful_strategy import ArhmmOilOuFaithful

# ---------------------------------------------------------------------------
# Cell 1 — data (3-leg prices already on disk)
# ---------------------------------------------------------------------------
prices = pd.read_parquet(NB / "prices.parquet")
volume = pd.read_parquet(NB / "volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)
assert list(prices.columns) == ["BZ=F", "CL=F", "SHANGHAI_CRUDE_FUTURES"] or set(prices.columns) >= {
    "BZ=F",
    "CL=F",
    "SHANGHAI_CRUDE_FUTURES",
}

SCOPE = {
    "spec": "arhmm-oil-spread-ou-optimal-exit",
    "universe_planned": ["BZ=F", "CL=F", "SHANGHAI_CRUDE_FUTURES"],
    "universe_loaded": list(prices.columns),
    "scope_notes": [
        "BZ=F/CL=F: yfinance Adj Close (≠ Datastream LLCC.01/NCLC.01 nearest-month roll).",
        "SHANGHAI_CRUDE_FUTURES: akshare SC0 CNY→USD via CNY=X (≠ Datastream SICC.01).",
        "Aligned intersection from 2018-03-26; no price ffill.",
    ],
    "costs_bps": {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71},
    "t_B": "2022-07-01",
    "N_volterra": 500,
    "start_date": str(prices.index[0].date()),
    "end_date": str(prices.index[-1].date()),
    "n_obs": int(len(prices)),
}
(NB / "cell1_meta.json").write_text(json.dumps(SCOPE, indent=2), encoding="utf-8")
print("CELL1", SCOPE["n_obs"], "bars", SCOPE["start_date"], "→", SCOPE["end_date"], SCOPE["universe_loaded"])

panel = DataPanel(
    prices,
    volume=volume,
    specs={
        "prices": FieldSpec(lag=0, missing="drop"),
        "volume": FieldSpec(lag=0, missing="drop"),
    },
    check_outliers=True,
)

# ---------------------------------------------------------------------------
# Cell 2–3 — strategy + costs
# ---------------------------------------------------------------------------
strat = ArhmmOilOuFaithful(
    T=1.0,
    r=0.01,
    N_volterra=500,
    bandwidth_alpha=0.20,
    m_em=10,
    N_regimes=2,
    ols_init_points=20,
    var_lags=2,
    t_B="2022-07-01",
)
print("CELL2", strat)

HALF_BPS = {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71}
costs = CompositeCostModel([Spread(half_bps=HALF_BPS)])
liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)
cost_meta = {
    "components": ["Spread(half_bps=per-leg)"],
    "half_bps": HALF_BPS,
    "liquidity": {"cap_pct": 0.10, "adv_lookback": 20},
    "note": (
        "Mapped paper c_*_bps 1:1 into Spread.half_bps. "
        "Effective round-trip per leg ≈ 2× listed bps if paper meant one-way."
    ),
}
(NB / "cell3_costs_meta.json").write_text(json.dumps(cost_meta, indent=2), encoding="utf-8")
print("CELL3", cost_meta["half_bps"])

# ---------------------------------------------------------------------------
# Cell 4 — engine
# ---------------------------------------------------------------------------
t_B = pd.Timestamp("2022-07-01")
train_dates = panel.dates[panel.dates < t_B]
test_dates = panel.dates[panel.dates >= t_B]
print(f"CELL4 train={len(train_dates)} test={len(test_dates)} — running…")
t0 = time.time()
eng = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=1_000_000.0)
result = eng.run(train_dates=train_dates, test_dates=test_dates)
elapsed = time.time() - t0
print(f"CELL4 done in {elapsed:.1f}s  equity_end={float(result.equity_curve.iloc[-1]):,.0f}")
print("  λ=", strat._lam)
print("  AR regimes=", strat._ar)
print("  boundary_cache keys=", len(strat._boundary_cache))

# ---------------------------------------------------------------------------
# Cell 5 — metrics
# ---------------------------------------------------------------------------
rets = result.returns.dropna()
eq = result.equity_curve
m = compute_metrics(
    rets,
    equity=eq,
    trades=getattr(result, "trades", None),
    costs=result.costs if hasattr(result, "costs") else None,
)
metrics = {
    "total_return": float(m.total_return),
    "ann_return": float(m.ann_return),
    "ann_vol": float(m.ann_vol),
    "sharpe": float(m.sharpe),
    "psr": float(m.psr),
    "max_drawdown": float(m.max_drawdown),
    "turnover": float(m.turnover) if m.turnover == m.turnover else None,
    "margin": float(m.margin) if m.margin == m.margin else None,
    "total_costs": float(m.total_costs) if m.total_costs == m.total_costs else None,
    "n_obs": int(m.n_obs),
    "elapsed_s": elapsed,
    "n_boundary_solves": len(strat._boundary_cache),
    "lambda": list(map(float, strat._lam)) if strat._lam else None,
    "ar_regimes": [[float(x) for x in row] for row in strat._ar] if strat._ar else None,
}
(NB / "cell5_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("CELL5", {k: metrics[k] for k in ("total_return", "sharpe", "psr", "max_drawdown", "total_costs")})

# ---------------------------------------------------------------------------
# Cell 6 — DSR K=1
# ---------------------------------------------------------------------------
K = 1
deflated = float(dsr(rets, K=K))
verdict = {
    "spec": SCOPE["spec"],
    "faithful": True,
    "K": K,
    "sharpe": metrics["sharpe"],
    "dsr_K1": deflated,
    "total_return": metrics["total_return"],
    "max_drawdown": metrics["max_drawdown"],
    "registry_action": "KILL" if (deflated != deflated or deflated < 0.95 or metrics["sharpe"] <= 0) else "HOLD_FOR_CORR",
    "gaps_vs_spec": [
        "AR-HMM: IS MarkovAutoregression fit + online Hamilton filter; not full filter-EM re-estimation every m=10.",
        "Short-long free boundaries via sign-flip of long-short (not full Section 4 solve).",
        "Price series are free proxies for Datastream continuous nearest-month rolls.",
    ],
}
(NB / "cell6_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
print("CELL6 DSR(K=1)=", deflated, "action=", verdict["registry_action"])
print("DONE")
