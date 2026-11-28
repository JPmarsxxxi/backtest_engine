"""Ranking-panel generators: stock-by-date panels for signal_eval-style checks (SPEC 5.1c).

Input is a (dates, stocks) panel of values (for example answers). No model-based fake answers are
made (K6). All three refuse missing values: filling them in is the user's decision.

- `PanelDateBlocks`: whole dates in blocks (K1, G1-G8); the block length is stated.
- `PanelStockResample`: whole stocks with replacement (K2, H1); each stock keeps its history.
- `PanelTwoWay`: Menzel (2017) Example 1.5. Y_it = Ybar + a_i + g_t + e_it, with a_i and g_t the
  centred stock and date means and e_it the remainder; the bootstrap draws a*, g* and e* independently
  with replacement from their estimated marginals. It treats dates as exchangeable (K4), and Menzel
  shows this simple form is not uniformly valid (it fails in the degenerate, no-clustering case, K3).

Weighted (S10): date blocks start with probability proportional to the date's weight (as `block_bootstrap`).
The two-way resample estimates the grand and stock means with the date weights and draws date effects, and
the remainders of each date, in proportion to the date's weight (INFERENCE: BRW's weighting applied to the
date dimension of Menzel's resample). Stock resampling keeps every date in order: with unequal weights a path
shorter than the data takes its stretch of consecutive dates from a start drawn in proportion to the start date's
weight, renormalised over the starts that fit (as moving blocks; INFERENCE). Without weights, or with equal weights,
the stretch starts at the first date, exactly as before weighting existed.
"""
from __future__ import annotations

import numpy as np

from mc_standard import chunk_comparison

from .base import (FitRefused, Fitted, check_weights, draw_rows, make_card, prepare, require, require_int,
                   row_probabilities, weights_record, weights_text)
from .resample import BLOCK_METHODS, REUSE, _suggestions, block_indices


class _PanelFitted(Fitted):
    def __init__(self, values: np.ndarray, probabilities: np.ndarray | None = None, **kwargs):
        super().__init__(**kwargs)
        self.values = values
        self.probabilities = probabilities  # Date draw probabilities; None draws uniformly.


class PanelDateBlocks:
    """Settings, all stated: `method` ('stationary', 'circular' or 'moving') and `block_length` (dates).
    Keep the block at least as long as any overlap in the answers (signal_eval's horizon)."""

    name = "panel_date_blocks"

    def __init__(self, *, method: str, block_length: int):
        self.settings = {"method": require("method", method, BLOCK_METHODS),
                         "block_length": require_int("block_length", block_length, minimum=1)}

    def fit(self, panel, *, weights, dates, learning_window, sealed_dates) -> "FittedDateBlocks":
        data = prepare(panel, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates)
        w = check_weights(weights, data.values.shape[0])
        comparison = chunk_comparison(self.settings["block_length"], data.values.shape[0])
        card = make_card(self.name, self.settings, time_step=data.time_step, discretization=REUSE,
                         known_bias=f"Links across block joins are cut; a block shorter than the answers' overlap "
                                    "or the signal's memory gives too many false alarms on slow signals "
                                    "(signal_eval's block null at block = horizon: 10.6%, AUDIT 3). Compare half "
                                    "and double the length." + weights_text(w),
                         learning_window=data.learning_window)
        record = {"method": f"{self.settings['method']} blocks of whole dates (K1)"
                            + ("" if w is None else ", block starts drawn in proportion to the date weight"),
                  "block_length": comparison, "n_dates": data.values.shape[0], "n_stocks": data.values.shape[1],
                  **_suggestions(data.values.mean(axis=1, keepdims=True)),
                  "weights": weights_record(w, data.values.shape[0])}
        return FittedDateBlocks(data.values, row_probabilities(w), card=card, fit_record=record,
                                n_assets=data.values.shape[1], settings=self.settings)


class FittedDateBlocks(_PanelFitted):
    name = PanelDateBlocks.name

    def _sample(self, rng, n_steps):
        rows = block_indices(rng, self.values.shape[0], n_steps, self.settings["method"],
                             self.settings["block_length"], self.probabilities)
        return self.values[rows]


class PanelStockResample:
    """Whole stocks drawn with replacement; dates stay in order. No settings: nothing is judged."""

    name = "panel_stock_resample"

    def fit(self, panel, *, weights, dates, learning_window, sealed_dates) -> "FittedStocks":
        data = prepare(panel, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates)
        w = check_weights(weights, data.values.shape[0])
        card = make_card(self.name, {}, time_step=data.time_step, discretization=REUSE,
                         known_bias="Treats stocks as independent: when shocks hit every stock on the same date, "
                                    "bands come out too narrow (H3)." + weights_text(w),
                         learning_window=data.learning_window)
        record = {"method": "whole stocks with replacement (K2, H1)", "n_dates": data.values.shape[0],
                  "n_stocks": data.values.shape[1], "weights": weights_record(w, data.values.shape[0])}
        return FittedStocks(data.values, card=card, fit_record=record, n_assets=data.values.shape[1], settings={},
                            probabilities=row_probabilities(w))


class FittedStocks(_PanelFitted):
    name = PanelStockResample.name

    def _sample(self, rng, n_steps):
        n_dates, n_stocks = self.values.shape
        if n_steps > n_dates:
            raise FitRefused("path_too_long", "Stock resampling keeps each stock's dates, so a path cannot be longer "
                             "than the data.", n_steps, f"<= {n_dates}")
        start = 0
        if self.probabilities is not None and n_steps < n_dates:
            starts = self.probabilities[:n_dates - n_steps + 1]
            start = int(draw_rows(rng, starts.size, None, starts / starts.sum()))
        return self.values[start:start + n_steps, rng.integers(0, n_stocks, n_stocks)]


class PanelTwoWay:
    """Menzel's additive two-way resample. No settings: nothing is judged."""

    name = "panel_two_way"

    def fit(self, panel, *, weights, dates, learning_window, sealed_dates) -> "FittedTwoWay":
        data = prepare(panel, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=3)
        y = data.values
        w = check_weights(weights, y.shape[0])
        if y.shape[1] < 2:
            raise FitRefused("too_few_assets", "A two-way resample needs at least two stocks.", y.shape[1], ">= 2")
        if w is None:
            grand = float(y.mean())
            stock = y.mean(axis=0) - grand
            date = y.mean(axis=1) - grand
            remainder = y - grand - stock[None, :] - date[:, None]
            share = {"stock_effects": float(stock.var()), "date_effects": float(date.var()),
                     "remainders": float(remainder.var())}
        else:
            weighted = lambda v: float(w @ v / w.sum())  # A date-weighted mean of a per-date quantity.
            grand = weighted(y.mean(axis=1))
            stock = w @ y / w.sum() - grand
            date = y.mean(axis=1) - grand
            remainder = y - grand - stock[None, :] - date[:, None]
            share = {"stock_effects": float(stock.var()), "date_effects": weighted(date**2) - weighted(date) ** 2,
                     "remainders": weighted((remainder**2).mean(axis=1)) - weighted(remainder.mean(axis=1)) ** 2}
        card = make_card(self.name, {}, time_step=data.time_step,
                         discretization="none: effects and remainders are redrawn from their estimated marginals",
                         known_bias="Treats dates as exchangeable, so overlapping answers and slow signals break it "
                                    "(K4); Menzel's simple additive form is not uniformly valid and fails when there "
                                    "is no clustering (K3)." + weights_text(w), learning_window=data.learning_window)
        record = {"method": "Menzel (2017) Example 1.5: a*, g*, e* drawn independently with replacement"
                            + ("" if w is None else "; date effects and remainders drawn in proportion to the "
                                                    "date weight"),
                  "grand_mean": grand, "variances": share, "n_dates": y.shape[0], "n_stocks": y.shape[1],
                  "weights": weights_record(w, y.shape[0])}
        out = FittedTwoWay(y, row_probabilities(w), card=card, fit_record=record, n_assets=y.shape[1], settings={})
        out.parts = (grand, stock, date, remainder.ravel())
        return out


class FittedTwoWay(_PanelFitted):
    name = PanelTwoWay.name

    def _sample(self, rng, n_steps):
        grand, stock, date, remainder = self.parts
        n_stocks = stock.size
        a = stock[rng.integers(0, n_stocks, n_stocks)]
        g = date[draw_rows(rng, date.size, n_steps, self.probabilities)]
        if self.probabilities is None:
            e = remainder[rng.integers(0, remainder.size, (n_steps, n_stocks))]
        else:  # Remainders are stored date by date (row-major), so each one carries its date's probability.
            cells = np.repeat(self.probabilities / n_stocks, n_stocks)
            e = remainder[draw_rows(rng, remainder.size, (n_steps, n_stocks), cells)]
        return grand + a[None, :] + g[:, None] + e
