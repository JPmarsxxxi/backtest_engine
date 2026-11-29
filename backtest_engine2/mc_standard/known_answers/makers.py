"""Made-up data where the truth is known. Nothing here reads real data.

Five data cases make up the four families of SPEC 5.5:

    tidy, fat_tails, slow_signals, and family 4's two forms: few_assets and linked_assets.

Each has a no-edge version and a planted-edge version of known size, as a price path and as
a stock-by-date score panel. The edge is how much of the signal is in the answer:

    answer = edge * signal + noise, where the signal has variance 1.

The signal at row t is known before the answer at row t, so nothing is peeking. The estimate
of the edge is `edge_statistic`, a plain average of signal times answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CASES = ("tidy", "fat_tails", "slow_signals", "few_assets", "linked_assets")
VERSIONS = ("no_edge", "planted")
KINDS = ("price_path", "panel")

# Shapes (dates, assets) and planted sizes are fixed so results compare across methods. Slow
# data holds few independent facts, so its planted edge has to be larger to be detectable.
PATH_DATES = 500
PANEL_DATES = 250
PANEL_ASSETS = {"tidy": 50, "fat_tails": 50, "slow_signals": 50, "few_assets": 5, "linked_assets": 200}
PLANTED = {
    ("price_path", "tidy"): 0.15, ("price_path", "fat_tails"): 0.2, ("price_path", "slow_signals"): 0.6,
    ("price_path", "few_assets"): 0.08, ("price_path", "linked_assets"): 0.05,
    ("panel", "tidy"): 0.03, ("panel", "fat_tails"): 0.04, ("panel", "slow_signals"): 0.15,
    ("panel", "few_assets"): 0.08, ("panel", "linked_assets"): 0.05,
}
SLOW_PHI = 0.98
TRAIT_SHARE = 0.5
GARCH = {"omega": 0.05, "alpha": 0.10, "beta": 0.85, "dof": 5.0}
LINKED = {"factor_sd": 2.0, "loading_sd": 0.5, "signal_loading": 0.5}
PATH_SCALE = 0.01  # One unit of made-up answer is 1% of price when building prices.


@dataclass(frozen=True)
class KnownData:
    kind: str
    case: str
    version: str
    signal: np.ndarray    # (dates,) or (dates, assets)
    answer: np.ndarray    # the same shape
    true_edge: float

    def prices(self, start: float = 100.0) -> np.ndarray:
        """The answer as a price path: compounded returns of `answer * PATH_SCALE`."""
        steps = self.answer * PATH_SCALE
        first = np.full((1, *steps.shape[1:]), start)
        return np.concatenate([first, start * np.exp(np.cumsum(steps, axis=0))], axis=0)


def _ar1(rng: np.random.Generator, shape: tuple[int, ...], phi: float) -> np.ndarray:
    """AR(1) with variance 1, started from its long-run distribution, column by column."""
    noise = rng.standard_normal(shape)
    series = np.empty(shape)
    series[0] = noise[0]
    scale = np.sqrt(1 - phi**2)
    for t in range(1, shape[0]):
        series[t] = phi * series[t - 1] + scale * noise[t]
    return series


def _garch_t(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """GARCH(1,1) with Student-t shocks, variance 1: fat tails and volatility clusters."""
    omega, alpha, beta, dof = GARCH["omega"], GARCH["alpha"], GARCH["beta"], GARCH["dof"]
    shocks = rng.standard_t(dof, shape) * np.sqrt((dof - 2) / dof)
    variance = np.full(shape[1:], omega / (1 - alpha - beta))
    out = np.empty(shape)
    for t in range(shape[0]):
        out[t] = np.sqrt(variance) * shocks[t]
        variance = omega + alpha * out[t] ** 2 + beta * variance
    return out


def _shape(kind: str, case: str) -> tuple[int, ...]:
    if kind == "panel":
        return (PANEL_DATES, PANEL_ASSETS[case])
    if case in ("few_assets", "linked_assets"):
        return (PANEL_DATES, PANEL_ASSETS[case])  # Several price paths at once.
    return (PATH_DATES,)


def _traits(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape[1:])


def _signal_and_noise(rng: np.random.Generator, kind: str, case: str, shape: tuple[int, ...]):
    if case == "slow_signals":
        if len(shape) == 2:
            # A persistent trait per stock plus slow drift, independent in signal and answer.
            # Each keeps variance 1. This is the trap in STANDARD.md M10.
            weight, rest = np.sqrt(TRAIT_SHARE), np.sqrt(1 - TRAIT_SHARE)
            signal = weight * _traits(rng, shape) + rest * _ar1(rng, shape, SLOW_PHI)
            noise = weight * _traits(rng, shape) + rest * _ar1(rng, shape, SLOW_PHI)
            return signal, noise
        return _ar1(rng, shape, SLOW_PHI), _ar1(rng, shape, SLOW_PHI)
    if case == "fat_tails":
        return rng.standard_normal(shape), _garch_t(rng, shape)
    if case == "linked_assets":
        # One shock hits all assets on a date, in proportion to each asset's loading. The
        # signal leans on the loading, so it is exposed to the shock with no average edge.
        loadings = rng.standard_normal(shape[1]) * LINKED["loading_sd"]
        factor = rng.standard_normal(shape[0]) * LINKED["factor_sd"]
        tilt = LINKED["signal_loading"]
        signal = (tilt * loadings / LINKED["loading_sd"]
                  + np.sqrt(1 - tilt**2) * rng.standard_normal(shape))
        return signal, np.outer(factor, loadings) + rng.standard_normal(shape)
    return rng.standard_normal(shape), rng.standard_normal(shape)  # tidy and few_assets


def make(case: str, version: str, kind: str, rng: np.random.Generator) -> KnownData:
    """Make one dataset. The true edge is exact, not estimated."""
    if case not in CASES or version not in VERSIONS or kind not in KINDS:
        raise ValueError(f"unknown data request {(case, version, kind)}")
    shape = _shape(kind, case)
    signal, noise = _signal_and_noise(rng, kind, case, shape)
    edge = PLANTED[(kind, case)] if version == "planted" else 0.0
    return KnownData(kind, case, version, signal, edge * signal + noise, true_edge(edge, shape))


def true_edge(edge: float, shape: tuple[int, ...]) -> float:
    """What edge_statistic averages to. Removing each date's mean loses a factor (N-1)/N."""
    return edge if len(shape) == 1 else edge * (shape[1] - 1) / shape[1]


def per_date_edge(signal: np.ndarray, answer: np.ndarray) -> np.ndarray:
    """One number per date: signal times answer, across assets after each date's mean is removed."""
    if signal.ndim == 1:
        return signal * answer
    s = signal - signal.mean(axis=1, keepdims=True)
    a = answer - answer.mean(axis=1, keepdims=True)
    return np.mean(s * a, axis=1)


def edge_statistic(signal: np.ndarray, answer: np.ndarray) -> float:
    """The simple estimator of the edge."""
    return float(per_date_edge(signal, answer).mean())
