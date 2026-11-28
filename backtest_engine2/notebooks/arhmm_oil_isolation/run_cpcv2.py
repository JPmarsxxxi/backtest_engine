"""CPCV v2 — same as run_cpcv.py but with the 2020-04-20 negative WTI print floored
at 0.01, matching arhmm_oil_kl_volterra's documented deviation. Without the floor the
engine's ratio-based MTM (engine.py:294-298) is undefined across the sign change and
CPCV equity diverges (observed: 350% vol, 385% drawdowns).

CAVEAT, same as the other run's: the floor caps that leg's loss at -100% where the
true loss was -306%, so it FLATTERS any fold whose test window contains 2020-04-20.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

NB = Path(__file__).resolve().parent
for p in (r"C:\Users\User\backtest_engine\backtest_engine2", r"C:\Users\User\backtest_engine", str(NB)):
    if p not in sys.path: sys.path.insert(0, p)

from arms import Arm0_Baseline, Arm5_SwitchingVar
from backtest.data import DataPanel, FieldSpec
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.splitters import CombinatorialPurgedCV
from backtest.engine import MultiPathEngine
from backtest.metrics import compute_metrics

ANN = 234
HALF_BPS = {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71}
CAPITAL = 1_000_000.0
PANEL_START = pd.Timestamp("2018-01-01")

prices = pd.read_parquet(NB/"prices.parquet"); volume = pd.read_parquet(NB/"volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)
n_floored = int((prices <= 0.01).sum().sum())
prices = prices.clip(lower=0.01)
print(f"floored {n_floored} bar(s) at 0.01")

panel = DataPanel(prices, volume=volume,
                  specs={"prices": FieldSpec(lag=0, missing="drop"),
                         "volume": FieldSpec(lag=0, missing="drop")}, check_outliers=False)

splitter = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=5, embargo_pct=0.01)
print(f"CPCV -> {splitter.n_splits()} splits, {splitter.n_paths()} paths, panel {len(panel.dates)} bars")
costs = CompositeCostModel([Spread(half_bps=HALF_BPS)]); liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)

out = {}
for label, cls, single in (("BASELINE (Sharpe 1.221)", Arm0_Baseline, 1.2214),
                           ("ARM5 switching_variance (Sharpe -0.789)", Arm5_SwitchingVar, -0.7892)):
    proto = cls(T=1.0, r=0.01, N_volterra=500, bandwidth_alpha=0.20, m_em=10,
                N_regimes=2, ols_init_points=20, var_lags=2, t_B=PANEL_START)
    print(f"\n{'='*78}\n{label}\n{'='*78}", flush=True)
    t0=time.time()
    mpr = MultiPathEngine(panel, proto, splitter, costs=costs, liquidity=liq,
                          initial_capital=CAPITAL).run(n_jobs=-1)
    rows=[]
    for col in mpr.path_returns.columns:
        rp = compute_metrics(mpr.path_returns[col].dropna(), mpr.path_equity[col].dropna(), ann_factor=ANN)
        rows.append({"path":col,"sharpe":rp.sharpe,"ann_return":rp.ann_return,"ann_vol":rp.ann_vol,
                     "total_return":rp.total_return,"max_drawdown":rp.max_drawdown,"psr":rp.psr})
    mp = pd.DataFrame(rows).set_index("path"); sh = mp["sharpe"]
    print(f"  ({time.time()-t0:.0f}s)"); print(mp.round(4).to_string())
    print(f"\n  single-path Sharpe : {single:+.4f}")
    print(f"  CPCV  min {sh.min():+.4f}  median {sh.median():+.4f}  mean {sh.mean():+.4f}  "
          f"max {sh.max():+.4f}  sd {sh.std():.4f}   positive {int((sh>0).sum())}/{len(sh)}")
    print(f"  mean path maxDD {mp['max_drawdown'].mean():.4f}  mean path ann_vol {mp['ann_vol'].mean():.4f}")
    out[label]={"single_path_sharpe":single,"sharpe_min":float(sh.min()),"sharpe_median":float(sh.median()),
                "sharpe_mean":float(sh.mean()),"sharpe_max":float(sh.max()),"sharpe_sd":float(sh.std()),
                "n_positive":int((sh>0).sum()),"n_paths":int(len(sh)),
                "mean_path_maxdd":float(mp["max_drawdown"].mean()),
                "mean_path_ann_vol":float(mp["ann_vol"].mean()),
                "per_path":{k:{kk:float(vv) for kk,vv in v.items()} for k,v in mp.T.to_dict().items()}}
(NB/"cpcv_results_floored.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nwrote cpcv_results_floored.json")
