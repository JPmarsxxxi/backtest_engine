"""Hand-off to the existing price engine (D50, D51, D54, D56). Nothing price-side is reimplemented: weights go to `Engine`/`DataPanel`
(or the `evaluate.run` quick scorecard) unchanged. Costs are required and must come from real quotes (the caller's CompositeCostModel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.alpha_pipeline import evaluate as _evaluate
from backtest.costs.base import CompositeCostModel
from backtest.data.panel import DataPanel
from backtest.data.panel import FieldSpec as PriceFieldSpec
from backtest.engine.engine import Engine
from backtest.risk.config import RiskConfig
from backtest.selection.dsr import dsr
from backtest.strategy.base import Strategy

from .guard import Guard
from .panel import SignalPanel

QUICK_LABEL = "quick score, not verdict"
PNL_DEFLATION_LABEL = "P&L-side deflated Sharpe from the price engine; separate from the score-mode deflated score"


class HandoffError(ValueError):
    pass


def scores_to_weights(scores: pd.DataFrame, *, positive_scores: str):
    """Centre each date's scores, then gross-normalise to sum |w| = 1. Returns (weights, flagged_dates).

    A date whose scores are all positive would become a long-only book if left alone; `positive_scores` must say what to do:
    'centre' (make it long/short) or 'long_only' (keep it long-only, gross-normalised only).
    """
    if positive_scores not in ("centre", "long_only"):
        raise HandoffError("positive_scores must be 'centre' or 'long_only'")
    v = scores.to_numpy(float)
    out = np.full(v.shape, np.nan)
    flagged = []
    for i, row in enumerate(v):
        ok = ~np.isnan(row)
        if not ok.any():
            continue
        r = row[ok]
        if (r > 0).all():
            flagged.append(scores.index[i])
            base = r if positive_scores == "long_only" else r - r.mean()
        else:
            base = r - r.mean()
        g = np.abs(base).sum()
        out[i, ok] = base / g if g > 0 else 0.0
    return pd.DataFrame(out, scores.index, scores.columns), pd.DatetimeIndex(flagged)


class PrecomputedAlpha(Strategy):
    """Precomputed weights as an engine Strategy; carries the spec sha256 (D17). Rebalances only on the dates that have weights."""

    def __init__(self, weights: pd.DataFrame, spec_sha256: str, risk: RiskConfig):
        self._w = weights.dropna(how="all")
        self.spec_sha256 = spec_sha256
        self.risk = risk
        idx = self._w.index
        self.rebalance_frequency = lambda dates: dates[dates.isin(idx)]

    def generate_weights(self, data, t):
        if t not in self._w.index:
            return pd.Series(0.0, index=data.assets)
        return self._w.loc[t].reindex(data.assets).fillna(0.0)


def check_alignment(panel: SignalPanel, scores: pd.DataFrame, prices: pd.DataFrame, guard: Guard) -> None:
    """Exact asset match, every score date a price date, no sealed price date (D51, D56). No silent fill."""
    if not prices.columns.equals(panel.assets):
        raise HandoffError("price columns must match the panel's stocks exactly; matching tickers to prices is out of scope")
    if not isinstance(prices.index, pd.DatetimeIndex) or not prices.index.is_monotonic_increasing:
        raise HandoffError("prices need an increasing DatetimeIndex")
    missing = scores.index[~scores.index.isin(prices.index)]
    if len(missing):
        raise HandoffError(f"{len(missing)} score date(s) are not price dates, first {missing[0].date()}; no silent fill")
    sealed = [s for s in guard.slices if s.sealed]
    hit = prices.index[np.any([(prices.index >= s.lo) & (prices.index < s.hi) for s in sealed], axis=0)] if sealed else prices.index[:0]
    if len(hit):
        guard.check("score", hit)
    if not np.isfinite(prices.to_numpy(float)[prices.notna().to_numpy()]).all():
        raise HandoffError("non-finite prices")


def non_sealed_dates(prices_index: pd.DatetimeIndex, guard: Guard) -> pd.DatetimeIndex:
    """The window to give MultiPathEngine: price dates outside every sealed block (D56)."""
    keep = np.ones(len(prices_index), bool)
    for s in guard.slices:
        if s.sealed:
            keep &= ~((prices_index >= s.lo) & (prices_index < s.hi))
    return prices_index[keep]


def _delay(weights: pd.DataFrame, prices_index: pd.DatetimeIndex, delay: int) -> pd.DataFrame:
    pos = prices_index.get_indexer(weights.index) + delay
    if (pos >= len(prices_index)).any():
        raise HandoffError("execution_delay pushes a weight row past the last price date")
    out = weights.copy()
    out.index = prices_index[pos]
    return out


def run_engine(*, panel: SignalPanel, scores: pd.DataFrame, prices: pd.DataFrame, spec_sha256: str, execution_delay: int, rebalance: str,
               positive_scores: str, risk: RiskConfig, costs, initial_capital: float) -> dict:
    """Scores -> weights -> the existing Engine over a DataPanel, with a required real cost model."""
    if rebalance != "on_score_dates":
        raise HandoffError("only rebalance='on_score_dates' is supported: positions are held between score dates")
    if not isinstance(execution_delay, (int, np.integer)) or execution_delay < 0:
        raise HandoffError("execution_delay must be an integer number of price rows >= 0")
    if execution_delay > 0 and any(s.lag > 0 for s in panel.specs.values()):
        raise HandoffError("a pipeline delay plus a field lag would shift the signal twice (D41)")
    if not isinstance(costs, CompositeCostModel) or not costs.models:
        raise HandoffError("a CompositeCostModel with at least one component is required (costs come from real quotes)")
    check_alignment(panel, scores, prices, panel.guard)
    weights, flagged = scores_to_weights(scores, positive_scores=positive_scores)
    w = _delay(weights.dropna(how="all"), prices.index, execution_delay)
    strat = PrecomputedAlpha(w, spec_sha256, risk)
    data = DataPanel(prices, specs={"prices": PriceFieldSpec(lag=0)}, check_outliers=False)
    result = Engine(data, strat, costs=costs, initial_capital=initial_capital).run()
    return dict(result=result, weights=w, flagged_all_positive=flagged, spec_sha256=spec_sha256,
                label="price engine run: the money verdict, once deflated with the shared registry K")


def run_quick(*, panel: SignalPanel, scores: pd.DataFrame, prices: pd.DataFrame, execution_delay: int, positive_scores: str,
              book_size: float, cost_bps, ann_factor: int, mode: str) -> dict:
    """The evaluate.run quick scorecard on held weights. cost_bps must be non-zero and from real quotes."""
    if np.all(np.asarray(cost_bps if not isinstance(cost_bps, (pd.Series, pd.DataFrame)) else cost_bps.to_numpy()) == 0):
        raise HandoffError("cost_bps must be non-zero (no zero-cost headline)")
    check_alignment(panel, scores, prices, panel.guard)
    weights, _ = scores_to_weights(scores, positive_scores=positive_scores)
    held = _delay(weights.dropna(how="all"), prices.index, execution_delay).reindex(prices.index).ffill()
    m = _evaluate.run(held, prices, book_size=book_size, cost_bps=cost_bps, mode=mode, ann_factor=ann_factor)
    return dict(metrics=m, label=QUICK_LABEL)


def pnl_deflation(returns: pd.Series, registry_total_k: int) -> dict:
    """P&L-side deflated Sharpe with the shared registry K (every score-mode trial counts), labelled separately."""
    K = max(int(registry_total_k), 1)
    return dict(K=K, deflated_sharpe=float(dsr(returns.dropna(), K=K)), label=PNL_DEFLATION_LABEL)
