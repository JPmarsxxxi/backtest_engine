"""Leak-free validation of the baseline (Sharpe 1.221) vs arm 5.

WHY THIS EXISTS: MultiPathEngine calls strategy.fit(data.as_of(train[-1])), which
truncates by DATE. CPCV train sets are non-contiguous, so train[-1] is usually the
last bar of the panel and fit() receives the test window too. Measured: 14/15 splits
leak. Here fit() is driven manually on the EXACT train dates.

Two validations:
  A) CPCV, 6 groups / 2 test / purge 5 / embargo 1%, fit on exact (non-contiguous)
     train dates. Reported per split.
  B) Walk-forward, expanding window: fit on everything strictly before the block,
     test on the block. No gaps, no ambiguity.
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
from backtest.engine import Engine
from backtest.engine.multi_path import _contiguous_segments
from backtest.metrics import compute_metrics

ANN = 234
HALF_BPS = {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71}
CAPITAL = 1_000_000.0

prices = pd.read_parquet(NB/"prices.parquet"); volume = pd.read_parquet(NB/"volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)
prices = prices.clip(lower=0.01)          # 2020-04-20 CL=F, engine MTM needs positive prices
panel = DataPanel(prices, volume=volume,
                  specs={"prices": FieldSpec(lag=0, missing="drop"),
                         "volume": FieldSpec(lag=0, missing="drop")}, check_outliers=False)
costs = CompositeCostModel([Spread(half_bps=HALF_BPS)]); liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)


def fit_on(strat, train_px):
    """Replicates base fit() but on an EXPLICIT train frame - no t_B date slicing."""
    strat._fit_lambda(train_px)
    S = strat._spread(train_px).dropna()
    strat._fit_arhmm(S)
    filt = strat._pi.copy()
    vals = S.values
    for k in range(1, len(vals)):
        filt = strat._filter_step(vals[k-1], vals[k], filt)
    strat._filt = filt
    strat._fitted = True
    strat._pos = 0; strat._entry_i = None; strat._boundary_cache.clear()
    return strat


def new(cls):
    # t_B at panel start so generate_weights' OOS gate never blocks; fit is driven manually
    return cls(T=1.0, r=0.01, N_volterra=500, bandwidth_alpha=0.20, m_em=10, N_regimes=2,
               ols_init_points=20, var_lags=2, t_B=pd.Timestamp("2018-01-01"))


def score(rets):
    r = rets.dropna()
    if len(r) < 5 or r.std() == 0: return None
    eq = (1+r).cumprod()
    return dict(n=len(r), sharpe=float(r.mean()/r.std()*np.sqrt(ANN)),
                total=float(eq.iloc[-1]-1), vol=float(r.std()*np.sqrt(ANN)),
                maxdd=float((eq/eq.cummax()-1).min()))


def run_test(strat, test_idx):
    pieces = []
    for seg in _contiguous_segments(test_idx, panel.dates):
        pieces.append(Engine(panel, strat, costs=costs, liquidity=liq,
                             initial_capital=CAPITAL).run(test_dates=seg).returns)
    return pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)


out = {}
# ---------------- A) CPCV, exact train dates ----------------
sp = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=5, embargo_pct=0.01)
splits = list(sp.split(panel.dates))
for label, cls in (("BASELINE", Arm0_Baseline), ("ARM5", Arm5_SwitchingVar)):
    rows = []
    for k, (tr, te) in enumerate(splits):
        s = fit_on(new(cls), prices.loc[tr])
        st = score(run_test(s, te))
        if st: rows.append({"split": k, **st})
    df = pd.DataFrame(rows).set_index("split")
    print(f"\n{'='*72}\nA) CPCV (leak-free)  {label}\n{'='*72}")
    print(df.round(4).to_string())
    sh = df["sharpe"]
    print(f"  min {sh.min():+.3f}  median {sh.median():+.3f}  mean {sh.mean():+.3f}  "
          f"max {sh.max():+.3f}  positive {int((sh>0).sum())}/{len(sh)}")
    out[f"cpcv_{label}"] = {"per_split": df.to_dict(orient="index"),
                            "median": float(sh.median()), "mean": float(sh.mean()),
                            "n_positive": int((sh>0).sum()), "n": int(len(sh))}

# ---------------- B) walk-forward, expanding ----------------
dates = panel.dates
n_blocks = 6
edges = [int(len(dates)*i/n_blocks) for i in range(n_blocks+1)]
for label, cls in (("BASELINE", Arm0_Baseline), ("ARM5", Arm5_SwitchingVar)):
    rows = []
    for b in range(2, n_blocks):                      # need >=2 blocks of history
        tr = dates[:edges[b]-5]                       # 5-bar purge
        te = dates[edges[b]:edges[b+1]]
        s = fit_on(new(cls), prices.loc[tr])
        st = score(run_test(s, te))
        if st: rows.append({"block": f"{te[0].date()}..{te[-1].date()}",
                            "train_bars": len(tr), **st})
    df = pd.DataFrame(rows).set_index("block")
    print(f"\n{'='*72}\nB) WALK-FORWARD (expanding, leak-free)  {label}\n{'='*72}")
    print(df.round(4).to_string())
    sh = df["sharpe"]
    print(f"  median {sh.median():+.3f}  mean {sh.mean():+.3f}  positive {int((sh>0).sum())}/{len(sh)}")
    out[f"walkfwd_{label}"] = {"per_block": df.to_dict(orient="index"),
                               "median": float(sh.median()), "mean": float(sh.mean()),
                               "n_positive": int((sh>0).sum()), "n": int(len(sh))}

(NB/"cv_clean_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print("\nwrote cv_clean_results.json")
