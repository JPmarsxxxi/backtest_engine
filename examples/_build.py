"""Build examples/end_to_end.ipynb from a list of cells (stdlib json, no nbformat)."""
import json
from pathlib import Path

CELLS = []


def _next_id() -> str:
    return f"cell_{len(CELLS):03d}"


def md(text: str) -> None:
    CELLS.append({
        "cell_type": "markdown",
        "id": _next_id(),
        "metadata": {},
        "source": text,
    })


def code(text: str) -> None:
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "id": _next_id(),
        "metadata": {},
        "outputs": [],
        "source": text,
    })


# === Section 1 — Setup =====================================================

md("""# Backtest Engine — End-to-End Walkthrough

This notebook demonstrates every category of the engine with detailed plots:
data + strategy + Engine + costs + risk + multi-path CPCV + all 21
`MetricsReport` fields + Monte Carlo nulls (`mc_generators`: generators chosen
from the known-answer record, `MonteCarloEngine`, tail realism) + the batch
fast path + DSR.

Start Jupyter from the **repo root** or from `examples/` — the data-loading
cell tries both.

## 1. Setup""")

code("""import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.data import DataPanel
from backtest.engine import Engine, MultiPathEngine
from backtest.costs import (
    Commission, Spread, MarketImpact, ShortBorrow,
    CompositeCostModel, LiquidityCap,
)
from backtest.splitters import WalkForward, CombinatorialPurgedCV
from backtest.metrics import compute_metrics, MetricsReport, sharpe_ratio, psr
from backtest.metrics.plot import plot_sharpe_distribution
from backtest.strategy import Strategy
from backtest.risk import RiskConfig
from backtest.registry import TrialRegistry
from backtest.selection import dsr

import sys
for _p in (Path("backtest_engine2"), Path("../backtest_engine2")):   # mc_generators lives here
    if _p.exists() and str(_p.resolve()) not in sys.path:
        sys.path.insert(0, str(_p.resolve()))
import mc_generators.selection as SEL
from mc_generators import MonteCarloEngine, sample_paths
from mc_generators.selection.select import null_variants
from mc_generators.selection.walk_forward import make_spec
from backtest.engine.batch import run_batch

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["figure.dpi"] = 100""")

code("""# Locate scratch data — works from repo root or from examples/.
for candidate in [Path("scratch/prices.parquet"), Path("../scratch/prices.parquet")]:
    if candidate.exists():
        DATA_DIR = candidate.parent
        break
else:
    raise FileNotFoundError(
        "Cannot find scratch/prices.parquet; "
        "start jupyter from repo root or examples/"
    )

prices = pd.read_parquet(DATA_DIR / "prices.parquet")
volume = pd.read_parquet(DATA_DIR / "volume.parquet")

print(f"Prices: {prices.shape[0]} bars × {prices.shape[1]} assets")
print(f"Date range: {prices.index[0].date()} → {prices.index[-1].date()}")
print(f"Assets: {list(prices.columns)}")
prices.head()""")

code("""panel = DataPanel(prices, volume=volume, check_outliers=False)
print(f"Panel: {len(panel.dates)} bars, {len(panel.assets_all)} assets")""")


# === Section 2 — Strategy ==================================================

md("""## 2. Strategy

Cross-sectional momentum: rank assets by past return, go long the top half
and short the bottom half. Implements both `generate_weights` (per-path,
used by `Engine`) and `generate_weights_batch` (vectorized, used by
`run_batch`).""")

code("""class XSMomentum(Strategy):
    \"\"\"Cross-sectional momentum, monthly rebalance, both interfaces.\"\"\"
    rebalance_frequency = "monthly"
    risk = RiskConfig(max_position=0.30, max_gross=1.0, max_net=1.0)

    def __init__(self, lookback: int = 60):
        self.lookback = lookback

    def __repr__(self):
        return f"XSMomentum(lookback={self.lookback})"

    def generate_weights(self, data, t):
        if len(data.prices) < self.lookback + 1:
            return pd.Series(0.0, index=data.assets)
        rets = data.prices.iloc[-1] / data.prices.iloc[-self.lookback - 1] - 1
        rets = rets.reindex(data.assets).dropna()
        if len(rets) < 2:
            return pd.Series(0.0, index=data.assets)
        median = rets.median()
        n = len(rets)
        w = pd.Series(0.0, index=rets.index)
        w[rets > median] = 1.0 / n
        w[rets < median] = -1.0 / n
        return w

    def generate_weights_batch(self, view, t):
        prices = view.prices  # (N, t+1, K)
        N, T_so_far, K = prices.shape
        if T_so_far < self.lookback + 1:
            return np.zeros((N, K))
        rets = prices[:, -1, :] / prices[:, -self.lookback - 1, :] - 1
        median = np.median(rets, axis=1, keepdims=True)
        w = np.zeros((N, K))
        w[rets > median] = 1.0 / K
        w[rets < median] = -1.0 / K
        return w

strat = XSMomentum(lookback=60)
print(strat)""")

code("""rebal = strat.rebalance_dates(panel.dates)
print(f"Rebalances: {len(rebal)} ({len(rebal) / (len(panel.dates) / 252):.1f}/year)")
print(f"First 5: {[d.date() for d in rebal[:5]]}")""")


# === Section 3 — Single-path Engine ========================================

md("""## 3. Single-Path Engine

`Engine.run()` returns a `BacktestResult`. Its `.summary()` plots a 2×2
dashboard (equity, drawdown, rolling Sharpe, asymptotic SR distribution)
and returns a `MetricsReport` with all 21 metrics.""")

code("""engine = Engine(panel, strat, initial_capital=1_000_000)
result = engine.run(start=panel.dates[252])  # 1y warmup
print(f"Bars: {len(result.equity_curve)}, Rebalances: {result.metadata['n_rebalances']}")
print(f"Final equity: ${result.equity_curve.iloc[-1]:,.0f}")""")

code("""report = result.summary()  # plots dashboard, returns MetricsReport""")

code("""# All 21 MetricsReport fields rendered as HTML table
report""")


# === Section 4 — Costs + Liquidity =========================================

md("""## 4. Costs + Liquidity

Composable cost model: commission + half-spread + market impact + short
borrow. Liquidity cap throttles trades to a fraction of recent ADV.""")

code("""costs = CompositeCostModel([
    Commission(bps=2),                                      # 2 bps commission
    Spread(half_bps=2),                                     # 2 bps half-spread
    MarketImpact(k=10, kind="sqrt", adv_lookback=20),       # sqrt impact
    ShortBorrow(annual_bps=300),                            # 3% annual borrow
])
liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)           # 10% ADV cap

result_costs = Engine(panel, strat, costs=costs, liquidity=liq).run(start=panel.dates[252])

print(f"Total cost ($):       {result_costs.costs.sum():>14,.0f}")
print(f"Net final equity ($): {result_costs.equity_curve.iloc[-1]:>14,.0f}")
print(f"Gross final equity ($): {result.equity_curve.iloc[-1]:>12,.0f}")""")

code("""fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(result.equity_curve.index, result.equity_curve, label="gross (no costs)", lw=1.5)
ax.plot(result_costs.equity_curve.index, result_costs.equity_curve, label="net (with costs)", lw=1.5)
ax.axhline(1_000_000, color="gray", ls="--", lw=0.8)
ax.set_ylabel("equity ($)")
ax.set_title("Cost impact on equity curve")
ax.legend()
plt.show()""")


# === Section 5 — Risk Overlay ==============================================

md("""## 5. Risk Overlay

`RiskConfig` clips per-asset positions, gross/net exposure, applies vol
targeting, and can flatten positions on drawdown.""")

code("""class XSMomTV(XSMomentum):
    risk = RiskConfig(
        max_position=0.20,
        max_gross=1.0,
        max_net=1.0,
        target_vol=0.10,        # annualized vol target
        vol_lookback=60,
    )
    def __repr__(self):
        return f"XSMomTV(lookback={self.lookback})"

result_tv = Engine(panel, XSMomTV(60), costs=costs, liquidity=liq).run(start=panel.dates[252])

ann_vol_default = float(result_costs.returns.std() * np.sqrt(252))
ann_vol_tv = float(result_tv.returns.std() * np.sqrt(252))
print(f"Realized ann. vol — default:        {ann_vol_default:.2%}")
print(f"Realized ann. vol — vol-targeted:   {ann_vol_tv:.2%}")""")


# === Section 6 — CPCV Multi-Path ===========================================

md("""## 6. CPCV Multi-Path

Combinatorial purged cross-validation produces multiple equity paths from
one dataset. Purging removes train labels overlapping test; embargo drops
train bars immediately after test windows. `MultiPathResult.summary()`
plots a per-path equity overlay + per-path Sharpe distribution.""")

code("""cv = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=21, embargo_pct=0.01)
mp = MultiPathEngine(
    panel, XSMomentum(60), cv,
    costs=costs, liquidity=liq, initial_capital=1_000_000,
)
mp_result = mp.run(dates=panel.dates[252:], n_jobs=1)
print(f"Splits: {mp_result.n_splits}, Paths: {mp_result.n_paths}")""")

code("""mp_agg = mp_result.summary()  # plots tearsheet, prints aggregate metrics""")


# === Section 7 — Metrics Deep-Dive =========================================

md("""## 7. Metrics Deep-Dive

`compute_metrics` produces a `MetricsReport` with: returns
(total/annualized/vol/PnL/costs/gross), risk-adjusted (Sharpe + SD + CI,
Sortino, Calmar, Modified Sharpe, PSR, MinTRL), tail (VaR, cVaR), drawdown
(max DD, time-under-water, longest underwater), and bookkeeping
(n_obs, ann_factor).""")

code("""rep = compute_metrics(
    result_costs.returns, result_costs.equity_curve,
    costs=result_costs.costs, ann_factor=252, ci_level=0.95,
)
rep""")

code("""fig, ax = plt.subplots(figsize=(10, 4.5))
plot_sharpe_distribution(rep.returns, ann_factor=252, ax=ax)
plt.show()""")


# === Section 8 — MC Layer ==================================================

md("""## 8. Monte Carlo nulls

Could the strategy's result come from returns with no edge? `mc_generators`
answers with nulls chosen by a frozen rule from the known-answer record (not by
hand), refitted walk forward before each block, each with its own sequential
p-value (`skills/10-simulation.md`). The old `backtest.simulation` package was
removed on 2026-11-21.

### 8.1 Which generators may serve as a null here

The selection diagnoses the real returns' features and keeps only the
generators whose record holds 5% false alarms on data with those features.
Three assets keep this quick.""")

code("""mc_assets = list(panel.assets_all[:3])
r_log, mc_dates_iso = MonteCarloEngine.train_returns(panel._prices[mc_assets])
td = SEL.train_data(r_log.to_numpy(), dates=mc_dates_iso,
                    learning_window=[mc_dates_iso[0][:10], mc_dates_iso[-1][:10]],
                    sealed_dates=[], kind="price_path",
                    hold_rows=21, nw_lag=21)   # XSMomentum rebalances monthly: ~21 bars held
selection = SEL.select(td, master_seed=0)
print("eligible nulls:", sorted(selection["nulls"]))
for name, d in selection["dropped"].items():
    print(f"  {name} not run: {d['reason'][:100]}")""")

md("""### 8.2 Sample paths from each eligible null""")

code("""fig, ax = plt.subplots(figsize=(10, 4))
for name, variant, settings in null_variants(selection):
    fitted = make_spec(name, settings).fit(
        r_log.to_numpy(), weights=None, dates=mc_dates_iso, sealed_dates=[],
        learning_window=[mc_dates_iso[0][:10], mc_dates_iso[-1][:10]])
    path = sample_paths(fitted, master_seed=0, namespace=name, n_paths=1,
                        n_steps=500, workers=1)[0, :, 0]      # log returns
    ax.plot(100 * np.exp(np.cumsum(path)), lw=1.0, label=f"{name}/{variant}")
ax.set_title(f"One generated path of {mc_assets[0]} per eligible null")
ax.legend()
plt.show()""")

md("""### 8.3 The book against each null, block by block

Fixed-signal null: the real positions stay, the returns are redrawn. One
p-value per null and block beside the 5% and K-deflated lines; never combined.
Tail realism checks that each null's generated returns have the real tails.""")

code("""W = result.weights[mc_assets]
mce = MonteCarloEngine(selection, workers=4)
mc_out = mce.price_nulls(r_log, {"xs_momentum": W}, block="1Y", fit_only="2Y",
                         k_cum=1, bars_per_year=252)
mc_out["realism"] = mce.realism(r_log, draws=50, block_length=5, stretches=8)
for name, t in mce.tables(mc_out).items():
    print(name)
    print(t.to_string(index=False))""")

code("""from IPython.display import Markdown
Markdown(mce.report_md({**mc_out, "no_null": selection["no_null"]}))""")

md("""### 8.4 Batch fast path

For strategies that implement `generate_weights_batch`, `run_batch`
(`backtest.engine.batch`) runs all paths in vectorized matrix operations.
Bit-equivalent to per-path Engine when there are no costs / liquidity / risk
overlay. Exploration only: no costs.""")

code("""name, variant, settings = null_variants(selection)[0]
fitted = make_spec(name, settings).fit(
    r_log.to_numpy(), weights=None, dates=mc_dates_iso, sealed_dates=[],
    learning_window=[mc_dates_iso[0][:10], mc_dates_iso[-1][:10]])
mc_dates = panel.dates[:1000]
paths_tensor = np.expm1(sample_paths(fitted, master_seed=0, namespace="batch",
                                     n_paths=20, n_steps=len(mc_dates), workers=1))
t0 = time.perf_counter()
batch_result = run_batch(
    XSMomentum(60), paths_tensor,
    assets=mc_assets, dates=mc_dates,
    warmup_bars=252, initial_capital=1_000_000,
)
print(f"Batch (N=20) on {name} paths: {time.perf_counter() - t0:.2f}s")""")

code("""batch_agg = batch_result.summary()""")


# === Section 9 — Selection / DSR ===========================================

md("""## 9. Selection Bias + DSR

Trying many strategies inflates the chance of finding a spurious edge. The
Deflated Sharpe Ratio (DSR) accounts for the number of trials. Compare PSR
vs DSR across a parameter sweep.""")

code("""sweep = [30, 45, 60, 90, 120, 180]
trial_results = []
for lb in sweep:
    r = Engine(panel, XSMomentum(lookback=lb), costs=costs, liquidity=liq).run(
        start=panel.dates[252]
    )
    rets = r.returns.dropna().values
    trial_results.append({
        "lookback": lb,
        "sharpe":   sharpe_ratio(rets, ann_factor=252),
        "psr_vs_0": psr(rets, sr_star=0.0, ann_factor=252),
        "dsr_K":    dsr(rets, K=len(sweep)),
    })

df = pd.DataFrame(trial_results)
print(df.round(3).to_string(index=False))""")

code("""fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(df))
w = 0.35
ax.bar(x - w/2, df["psr_vs_0"], w, label="PSR (vs 0)", color="C0")
ax.bar(x + w/2, df["dsr_K"], w, label=f"DSR (K={len(sweep)})", color="C3")
ax.set_xticks(x)
ax.set_xticklabels([f"lb={lb}" for lb in df["lookback"]])
ax.set_ylabel("probability")
ax.set_title("PSR vs DSR — multiple-testing deflation")
ax.legend()
ax.set_ylim(0, 1)
plt.show()""")

code("""# Optional: register trials via TrialRegistry — supports effective-K via clustering
import tempfile

with tempfile.TemporaryDirectory() as tmpdir:
    reg = TrialRegistry(tmpdir)
    fake_graph = Path(tmpdir) / "graph.png"
    fake_graph.write_bytes(b"fake")  # registry requires a causal-graph artifact

    for lb in sweep:
        reg.run(
            Engine(panel, XSMomentum(lookback=lb), costs=costs, liquidity=liq),
            causal_graph_path=str(fake_graph),
            family="xs_momentum",
            start=panel.dates[252],
        )

    K_count = reg.k(family="xs_momentum")
    K_eff = reg.k(family="xs_momentum", method="effective", threshold=0.7)
    print(f"K registered: {K_count}, effective K (correlation-clustered): {K_eff}")""")


# === Section 10 — Takeaways ================================================

md("""## 10. Takeaways

You've now seen every category of the engine + Monte Carlo nulls
end-to-end:

- **Data**: `DataPanel` with PIT enforcement, missing-data policies,
  universe filtering.
- **Strategy**: `Strategy` subclass with `generate_weights` (per-path) and
  optionally `generate_weights_batch` (vectorized).
- **Engine**: single-path `Engine.run()` returning `BacktestResult` with
  full `MetricsReport`.
- **Costs**: `Commission`, `Spread`, `MarketImpact`, `ShortBorrow`
  composable via `CompositeCostModel`; `LiquidityCap` for ADV constraints.
- **Risk**: `RiskConfig` for per-asset/gross/net caps, vol targeting,
  drawdown breaker.
- **Splitters**: `WalkForward`, `CombinatorialPurgedCV` with purging and
  embargo.
- **MultiPathEngine**: parallel CPCV paths via joblib.
- **Metrics**: 21-field `MetricsReport`; PSR, DSR, MinTRL with confidence
  intervals.
- **Monte Carlo nulls**: `mc_generators.selection` (nulls chosen from the
  known-answer record), `mc_generators.MonteCarloEngine` (walk-forward nulls,
  sequential p-values, tail realism); `backtest.engine.batch.run_batch`
  (bit-equivalent vectorized fast path).
- **Selection**: DSR-deflated Sharpe accounting for multiple trials,
  effective-K via correlation clustering in the registry.

For deeper documentation see `backtest_engine2/skills/10-simulation.md` (Monte Carlo) and
`STRATEGY_GUIDE.md` (strategy-authoring patterns).""")


# === Build and write =======================================================

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT = Path(__file__).parent / "end_to_end.ipynb"
OUT.write_text(json.dumps(NOTEBOOK, indent=1))
print(f"Wrote {OUT} with {len(CELLS)} cells")
