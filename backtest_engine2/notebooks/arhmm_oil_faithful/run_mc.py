# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
"""Stage 8 Monte Carlo for faithful arhmm-oil merge."""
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
from backtest.simulation import (
    MonteCarloEngine,
    BlockBootstrapGenerator,
    GaussianGenerator,
    PermutationGenerator,
    GeneratorValidator,
)
from faithful_strategy import ArhmmOilOuFaithful

prices = pd.read_parquet(NB / "prices.parquet")
volume = pd.read_parquet(NB / "volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)

panel = DataPanel(
    prices,
    volume=volume,
    specs={
        "prices": FieldSpec(lag=0, missing="drop"),
        "volume": FieldSpec(lag=0, missing="drop"),
    },
    check_outliers=False,
)

HALF_BPS = {"BZ=F": 5.8, "CL=F": 20.24, "SHANGHAI_CRUDE_FUTURES": 53.71}
costs = CompositeCostModel([Spread(half_bps=HALF_BPS)])
liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)

# Real single-path returns for generator fit (OOS only)
strat0 = ArhmmOilOuFaithful(N_volterra=500)
t_B = pd.Timestamp("2022-07-01")
train = panel.dates[panel.dates < t_B]
test = panel.dates[panel.dates >= t_B]
print("fitting real path for generator calibration…")
real = Engine(panel, strat0, costs=costs, liquidity=liq).run(train_dates=train, test_dates=test)
# Multi-asset returns for generators: use panel price returns (strategy edge lives in cointegration of prices)
# Align dates to return rows (pct_change drops first bar)
mc_dates = panel.dates[1:]
real_asset_rets = panel._prices.pct_change().loc[mc_dates].to_numpy()
print("real_asset_rets", real_asset_rets.shape, "mc_dates", len(mc_dates))

gens = {
    "gaussian": GaussianGenerator.fit(real_asset_rets),
    "block_bootstrap": BlockBootstrapGenerator.fit(real_asset_rets),
    "permutation": PermutationGenerator(real_asset_rets),
}

validator = GeneratorValidator(real_asset_rets, n_paths=20, seed=0)
val_report = {}
for name, gen in gens.items():
    vr = validator.validate(gen)
    failed = [m for m, p in vr.passed.items() if not p]
    val_report[name] = {"overall_passed": bool(vr.overall_passed), "failed": failed}
    print(f"validate {name}: passed={vr.overall_passed} failed={failed}")

(NB / "cell8_validator.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

# Factory so each MC worker gets a fresh strategy (stateful)
def make_strat():
    return ArhmmOilOuFaithful(N_volterra=500)

N_PATHS = 200  # stress test; raise if SE still wide
print(f"MC run n_paths={N_PATHS} × {len(gens)} gens …")
print("NOTE: LiquidityCap dropped for MC — panel_from_returns has no volume field.")
t0 = time.time()
mc = MonteCarloEngine(
    strategy=make_strat,
    generators=gens,
    assets=list(panel.assets_all),
    dates=mc_dates,
    costs=costs,
    liquidity=None,  # synthetic panels have no volume
    initial_capital=1_000_000.0,
    warmup_bars=60,
).run(n_paths=N_PATHS, seed=0, n_jobs=-1)
elapsed = time.time() - t0
print(f"MC done in {elapsed/60:.1f} min")

table = mc.sensitivity_table(
    metrics=("sharpe", "total_return", "max_drawdown", "ann_return", "psr"),
    quantiles=(0.05, 0.50, 0.95),
)
print(table.to_string())
table.to_csv(NB / "cell8_mc_sensitivity.csv")

agg = mc.aggregate_metrics()
slim = {
    g: {
        k: float(v)
        for k, v in stats.items()
        if k.startswith(("sharpe_", "total_return_", "max_drawdown_", "ann_return_", "psr_"))
    }
    for g, stats in agg.items()
}
from backtest.metrics import compute_metrics

real_sharpe = float(
    compute_metrics(real.returns.dropna(), equity=real.equity_curve).sharpe
)
out = {
    "n_paths": N_PATHS,
    "elapsed_s": elapsed,
    "validator": val_report,
    "aggregate": slim,
    "real_oos_sharpe": real_sharpe,
    "note": (
        "Generators fit on multi-asset price returns; MC paths destroy cointegration under "
        "gaussian/permutation — block_bootstrap preserves local dependence. "
        "LiquidityCap omitted (panel_from_returns has no volume). Costs still on."
    ),
}
(NB / "cell8_mc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("wrote cell8_mc.json")
