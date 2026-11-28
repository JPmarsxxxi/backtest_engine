"""Resampling generators: whole dates drawn from the observed rows (SPEC 5.1).

- `IidResample`: dates with replacement (Brock et al.'s first null, V6(1); a typical realisation, R1).
- `Permutation`: dates without replacement (a constrained realisation, R1).
- `BlockBootstrap`: stationary, circular or moving blocks of whole dates. The block length is a
  stated setting; `mc_standard.blocks` informs it and the fit record shows half and double (G1-G8).

Weighted (S10): rows, or block starts for block methods, are drawn with probability proportional to the
row weight (exponentially weighted historical simulation, Boudoukh, Richardson, Whitelaw 1998; applying the
weights to block starts is INFERENCE). Equal weights draw uniformly, exactly as without weights. A
weighted permutation draws rows one at a time without replacement, each with probability proportional to its weight
among the rows not yet drawn (the same rule applied without replacement: INFERENCE); a path as long as the data
still uses every row once, so there the weights change only the order.

The input rows are treated as log returns. Every path is made of observed rows, so paths reuse
history; a path longer than the data repeats rows (SPEC section 6).
"""
from __future__ import annotations

import numpy as np

from mc_standard import CheckFailure, chunk_comparison, suggest_block_length

from .base import (FitData, FitRefused, Fitted, check_weights, draw_rows, make_card, prepare, require, require_int,
                   row_probabilities, weights_record, weights_text)

REUSE = ("none: paths are made of observed rows, so they reuse history; a path longer than the data "
         "repeats rows")


class _Resampled(Fitted):
    def __init__(self, data: FitData, probabilities: np.ndarray | None = None, **kwargs):
        super().__init__(**kwargs)
        self.values = data.values
        self.probabilities = probabilities  # Row draw probabilities; None draws uniformly.


def _card(name: str, settings: dict, data: FitData, known_bias: str, weights: np.ndarray | None = None):
    return make_card(name, settings, time_step=data.time_step, discretization=REUSE,
                     known_bias=known_bias + weights_text(weights), learning_window=data.learning_window)


# ------------------------------------------------------------------------------------------ i.i.d. resample
class IidResample:
    """Dates drawn with replacement, whole cross-section per date. No settings: nothing is judged."""

    name = "iid_resample"

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedIid":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates)
        w = check_weights(weights, data.values.shape[0])
        card = _card(self.name, {}, data, "Breaks all time order: on slowly moving data a luck test with this null "
                     "gives far too many false alarms (old generators that break time order: 41-42% against 5%, "
                     "AUDIT 3.1)", w)
        record = {"method": "dates drawn with replacement (V6(1))"
                            + ("" if w is None else ", with probability proportional to the row weight (BRW 1998)"),
                  "n_dates": data.values.shape[0], "n_assets": data.values.shape[1],
                  "weights": weights_record(w, data.values.shape[0])}
        return FittedIid(data, row_probabilities(w), card=card, fit_record=record, n_assets=data.values.shape[1],
                         settings={})


class FittedIid(_Resampled):
    name = IidResample.name

    def _sample(self, rng, n_steps):
        return self.values[draw_rows(rng, self.values.shape[0], n_steps, self.probabilities)]


# ------------------------------------------------------------------------------------------ permutation
class Permutation:
    """Dates shuffled without replacement. A path can be at most as long as the data."""

    name = "permutation"

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedPermutation":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates)
        w = check_weights(weights, data.values.shape[0])
        card = _card(self.name, {}, data, "Breaks time order: not a null for slowly moving data (old permutation "
                     "generator: 42.5% false alarms on slow signals, AUDIT 3)", w)
        record = {"method": "dates shuffled without replacement (R1)", "n_dates": data.values.shape[0],
                  "n_assets": data.values.shape[1], "weights": weights_record(w, data.values.shape[0])}
        return FittedPermutation(data, card=card, fit_record=record, n_assets=data.values.shape[1], settings={},
                                 probabilities=row_probabilities(w))


class FittedPermutation(_Resampled):
    name = Permutation.name

    def _sample(self, rng, n_steps):
        n = self.values.shape[0]
        if n_steps > n:
            raise FitRefused("path_too_long", "A permutation cannot be longer than the data.", n_steps, f"<= {n}")
        if self.probabilities is None:
            return self.values[rng.permutation(n)[:n_steps]]
        return self.values[draw_without_replacement(rng, self.probabilities, n_steps)]


def draw_without_replacement(rng: np.random.Generator, probabilities: np.ndarray, k: int) -> np.ndarray:
    """k distinct rows, each drawn with probability proportional to its weight among the rows not yet drawn. Draws
    from the full probabilities and skips rows already taken (a skipped draw leaves the next accepted one distributed
    as the weights over the remaining rows); after many skips the rest is drawn from the renormalised remainder."""
    n = probabilities.size
    taken = np.zeros(n, dtype=bool)
    out = np.empty(k, dtype=np.int64)
    filled, tries = 0, 0
    while filled < k and tries < 20 * k:
        for row in draw_rows(rng, n, k - filled, probabilities):
            tries += 1
            if not taken[row]:
                taken[row] = True
                out[filled] = row
                filled += 1
                if filled == k:
                    break
    while filled < k:
        rest = np.flatnonzero(~taken)
        q = probabilities[rest]
        row = int(rest[draw_rows(rng, rest.size, None, q / q.sum())])
        taken[row] = True
        out[filled] = row
        filled += 1
    return out


# ------------------------------------------------------------------------------------------ block bootstrap
BLOCK_METHODS = ("stationary", "circular", "moving")


def block_indices(rng: np.random.Generator, n: int, n_steps: int, method: str, length: int,
                  probabilities: np.ndarray | None = None) -> np.ndarray:
    """Row indices for one path. Stationary: geometric lengths with mean `length`, circular wrap
    (Politis-Romano). Circular: fixed length, circular wrap. Moving: fixed length, starts in [0, n - length].
    With row probabilities a block starts at row i with probability proportional to its weight (for moving
    blocks, renormalised over the admissible starts)."""
    out = np.empty(n_steps, dtype=np.int64)
    filled = 0
    starts = None
    if probabilities is not None:
        starts = probabilities if method != "moving" else probabilities[:n - length + 1] / probabilities[
            :n - length + 1].sum()
    while filled < n_steps:
        if method == "stationary":
            start = int(rng.integers(0, n)) if starts is None else int(draw_rows(rng, n, None, starts))
            size = int(rng.geometric(1.0 / length))
            rows = (start + np.arange(size)) % n
        elif method == "circular":
            start = int(rng.integers(0, n)) if starts is None else int(draw_rows(rng, n, None, starts))
            rows = (start + np.arange(length)) % n
        else:
            start = (int(rng.integers(0, n - length + 1)) if starts is None
                     else int(draw_rows(rng, n - length + 1, None, starts)))
            rows = start + np.arange(length)
        take = min(rows.size, n_steps - filled)
        out[filled:filled + take] = rows[:take]
        filled += take
    return out


def _suggestions(values: np.ndarray) -> dict:
    """Politis-White suggestions per asset (corrected constant), as information for the human (G7)."""
    found, failures = [], 0
    for column in values.T:
        try:
            found.append(suggest_block_length(column)["stationary"])
        except CheckFailure:
            failures += 1
    if not found:
        return {"politis_white_stationary": "unavailable", "assets_without_suggestion": failures}
    return {"politis_white_stationary": {"min": float(np.min(found)), "median": float(np.median(found)),
                                         "max": float(np.max(found)), "assets": len(found)},
            "assets_without_suggestion": failures,
            "note": "A suggestion only (G7): the block length is stated, never taken from here."}


class BlockBootstrap:
    """Blocks of whole dates.

    Settings, all stated: `method` ('stationary', 'circular' or 'moving') and `block_length`
    (rows; for 'stationary' the mean length). A length of at least the data length raises G5.
    """

    name = "block_bootstrap"

    def __init__(self, *, method: str, block_length: int):
        self.method = require("method", method, BLOCK_METHODS)
        self.block_length = require_int("block_length", block_length, minimum=1)
        self.settings = {"method": self.method, "block_length": self.block_length}

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedBlock":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates)
        n = data.values.shape[0]
        w = check_weights(weights, n)
        comparison = chunk_comparison(self.block_length, n)  # G5 if the length is impossible for this data.
        card = _card(self.name, self.settings, data,
                     f"Dependence beyond {self.block_length} rows is cut at block joins; a block shorter than the "
                     "data's memory under-states slow signals (an old block null with block = horizon gave 10.6% "
                     "false alarms on slow signals, AUDIT 3). Compare results at half and double the length.", w)
        record = {"method": f"{self.method} block bootstrap of whole dates"
                            + ("" if w is None else ", block starts drawn in proportion to the row weight"),
                  "block_length": comparison, "n_dates": n, "n_assets": data.values.shape[1],
                  **_suggestions(data.values), "weights": weights_record(w, n)}
        return FittedBlock(data, row_probabilities(w), card=card, fit_record=record, n_assets=data.values.shape[1],
                           settings=self.settings)


class FittedBlock(_Resampled):
    name = BlockBootstrap.name

    def _sample(self, rng, n_steps):
        rows = block_indices(rng, self.values.shape[0], n_steps, self.settings["method"],
                             self.settings["block_length"], self.probabilities)
        return self.values[rows]
