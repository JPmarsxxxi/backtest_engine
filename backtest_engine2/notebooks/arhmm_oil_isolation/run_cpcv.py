"""CPCV on the BASELINE (the Sharpe 1.221 configuration).

Geometry matched to arhmm_oil_kl_volterra/_cell08.py so the two are comparable:
  n_groups=6, n_test_groups=2, purge_bars=5, embargo_pct=0.01, full 1957-bar panel,
  ann_factor=234.

ONE necessary modification, documented: base_strategy.generate_weights hard-gates
trading with `if dates[i] < self.t_B: return zero`, and fit() slices train as
`px < t_B`. With a fixed t_B=2022-07-01 every CPCV fold whose test window predates
that date would trade nothing. The gate is therefore moved to the panel start so
each fold trades its own test window, and fit() uses whatever train slice the
splitter hands it. Nothing else about the strategy changes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

NB = Path(__file__).resolve().parent
for p in (r"C:\Users\User\backtest_engine\backtest_engine2",
          r"C:\Users\User\backtest_engine", str(NB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arms import Arm0_Baseline, Arm5_SwitchingVar
from run_arms import panel, HALF_BPS, CAPITAL
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.splitters import CombinatorialPurgedCV
from backtest.engine import MultiPathEngine
from backtest.metrics import compute_metrics

ANN = 234
N_GROUPS, N_TEST_GROUPS, PURGE_BARS, EMBARGO_PCT = 6, 2, 5, 0.01
PANEL_START = pd.Timestamp("2018-01-01")     # before the first bar -> gate never blocks

splitter = CombinatorialPurgedCV(n_splits=N_GROUPS, n_test_groups=N_TEST_GROUPS,
                                 purge_bars=PURGE_BARS, embargo_pct=EMBARGO_PCT)
_splits = list(splitter.split(panel.dates))
print(f"CPCV n_groups={N_GROUPS} n_test={N_TEST_GROUPS} purge={PURGE_BARS} "
      f"embargo={EMBARGO_PCT}  -> {splitter.n_splits()} splits, {splitter.n_paths()} paths")
print(f"  panel {len(panel.dates)} bars; group ~{len(panel.dates)/N_GROUPS:.0f} bars "
      f"~{len(panel.dates)/N_GROUPS/ANN:.2f} yr")
print(f"  materialised {len(_splits)} pairs; train {min(len(a) for a,_ in _splits)}-"
      f"{max(len(a) for a,_ in _splits)}, test {min(len(b) for _,b in _splits)}-"
      f"{max(len(b) for _,b in _splits)}")

costs = CompositeCostModel([Spread(half_bps=HALF_BPS)])
liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)

out = {}
for label, cls, single in (("BASELINE (shared variance, Sharpe 1.221)", Arm0_Baseline, 1.2214),
                           ("ARM 5 (switching variance, Sharpe -0.789)", Arm5_SwitchingVar, -0.7892)):
    proto = cls(T=1.0, r=0.01, N_volterra=500, bandwidth_alpha=0.20, m_em=10,
                N_regimes=2, ols_init_points=20, var_lags=2, t_B=PANEL_START)
    print(f"\n{'='*78}\n{label}\n{'='*78}", flush=True)
    t0 = time.time()
    mpe = MultiPathEngine(panel, proto, splitter, costs=costs, liquidity=liq,
                          initial_capital=CAPITAL)
    mpr = mpe.run(n_jobs=-1)
    print(f"  ran {mpr.n_splits} splits -> {mpr.n_paths} paths in {time.time()-t0:.0f}s")

    rows = []
    for col in mpr.path_returns.columns:
        ret = mpr.path_returns[col].dropna()
        eq = mpr.path_equity[col].dropna()
        rp = compute_metrics(ret, eq, ann_factor=ANN)
        rows.append({"path": col, "n_obs": rp.n_obs, "sharpe": rp.sharpe,
                     "ann_return": rp.ann_return, "ann_vol": rp.ann_vol,
                     "total_return": rp.total_return, "max_drawdown": rp.max_drawdown,
                     "psr": rp.psr})
    mp = pd.DataFrame(rows).set_index("path")
    print(mp.round(4).to_string())
    sh = mp["sharpe"]
    print(f"\n  single-path (fixed t_B) Sharpe : {single:+.4f}")
    print(f"  CPCV paths  min {sh.min():+.4f}  median {sh.median():+.4f}  "
          f"mean {sh.mean():+.4f}  max {sh.max():+.4f}  sd {sh.std():.4f}")
    print(f"  paths positive: {int((sh>0).sum())}/{len(sh)}")
    print(f"  mean path maxDD {mp['max_drawdown'].mean():.4f} "
          f"(single-path was 0.0509 for baseline)")
    out[label] = {"single_path_sharpe": single,
                  "per_path": mp.to_dict(),
                  "sharpe_min": float(sh.min()), "sharpe_median": float(sh.median()),
                  "sharpe_mean": float(sh.mean()), "sharpe_max": float(sh.max()),
                  "sharpe_sd": float(sh.std()), "n_positive": int((sh > 0).sum()),
                  "n_paths": int(len(sh)),
                  "mean_path_maxdd": float(mp["max_drawdown"].mean())}

(NB / "cpcv_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print("\nwrote cpcv_results.json")
