"""New known-answer families and graded strengths (selection/SPEC.md S12).

Same design as mc_standard's makers: answer = edge * signal + noise, signal of variance 1 known before the
answer, noise of variance 1 carrying the feature, a no-edge and a planted version, as a price path (and as a
panel where the feature is cross-sectional). Each family has several strengths, so the record measures the
smallest strength at which some generator's false-alarm interval lies above 5% (the S11 threshold).

The strength grid is the user's V7 decision: proposed in BUILD_LOG (Stage 3) and run only once approved.
`long_memory` (added 2026-11-16, user decision L2): long-memory volatility, 2,500 rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

from mc_standard import run_repetitions
from mc_standard.gate import gate_rate
from mc_standard.known_answers.battery import ALPHA, Measured
from mc_standard.known_answers.makers import LINKED, PATH_SCALE, SLOW_PHI, TRAIT_SHARE, KnownData, true_edge

PATH_ROWS = 500           # As mc_standard's PATH_DATES, so new and old rows compare.
MULTI_ROWS = 250          # As mc_standard's PANEL_DATES (multi-asset paths and panels).
PANEL_STOCKS = 50
CLUSTER_PERSISTENCE = 0.97
REGIME_STAYS = (0.98, 0.95)
CORRELATION_LEVEL = 0.3
CORRELATION_PERSISTENCE = 0.97
CORRELATION_ASSETS = 5
LONG_ROWS = 2500          # User decision L2: long memory needs long series.
LOGVOL_SD = 0.7           # Sd of log volatility in the long-memory family (stated design choice, BUILD_LOG Stage 4).

# V7 PROPOSAL (awaiting the user's approval): family -> kinds, strength name, strengths, planted edge per kind.
FAMILIES: dict[str, dict] = {
    "clustering": {"kinds": ("price_path",), "strength": "GARCH alpha at persistence 0.97",
                   "strengths": (0.03, 0.06, 0.10, 0.15), "planted": {"price_path": 0.15}},
    "regimes": {"kinds": ("price_path",), "strength": "sd ratio of two states (stays 0.98, 0.95)",
                "strengths": (1.5, 2.0, 3.0, 4.0), "planted": {"price_path": 0.15}},
    "moving_correlation": {"kinds": ("price_path",), "strength": "DCC a at a + b = 0.97, S = 0.3, 5 assets",
                           "strengths": (0.02, 0.05, 0.10), "planted": {"price_path": 0.08}},
    "fat_tails_graded": {"kinds": ("price_path",), "strength": "Student t degrees of freedom (i.i.d.)",
                         "strengths": (10.0, 6.0, 4.0, 3.0), "planted": {"price_path": 0.2}},
    "slow_signals_graded": {"kinds": ("price_path", "panel"), "strength": "AR(1) phi of signal and noise",
                            "strengths": (0.9, 0.95, 0.98, 0.995), "planted": {"price_path": 0.6, "panel": 0.15}},
    "few_assets_graded": {"kinds": ("price_path", "panel"), "strength": "number of assets",
                          "strengths": (2, 3, 5, 10), "planted": {"price_path": 0.08, "panel": 0.08}},
    "linked_assets_graded": {"kinds": ("price_path", "panel"), "strength": "common factor sd (200 assets)",
                             "strengths": (0.5, 1.0, 2.0, 3.0), "planted": {"price_path": 0.05, "panel": 0.05}},
    "long_memory": {"kinds": ("price_path",), "strength": "fractional d of log volatility (ARFIMA(0,d,0))",
                    "strengths": (0.1, 0.2, 0.3, 0.4), "planted": {"price_path": 0.07}},
}
PENDING: dict[str, str] = {}
# Which S11 feature each family measures (the threshold it sets).
FEATURE_OF = {"clustering": "clustering", "regimes": "regimes", "moving_correlation": "moving_correlation",
              "fat_tails_graded": "fat_tails", "slow_signals_graded": "slow_signal",
              "few_assets_graded": "few_assets", "linked_assets_graded": "linked_assets",
              "long_memory": "long_memory"}


# ------------------------------------------------------------------------------------------ noise makers
def _ar1(rng, shape, phi):
    noise = rng.standard_normal(shape)
    out = np.empty(shape)
    out[0] = noise[0]
    scale = math.sqrt(1 - phi**2)
    for t in range(1, shape[0]):
        out[t] = phi * out[t - 1] + scale * noise[t]
    return out


def garch_noise(rng, shape, alpha):
    """GARCH(1,1), normal shocks, unconditional variance 1 (Bollerslev 1986 eq. for the variance)."""
    beta = CLUSTER_PERSISTENCE - alpha
    omega = 1 - CLUSTER_PERSISTENCE
    z = rng.standard_normal(shape)
    h = np.ones(shape[1:])
    out = np.empty(shape)
    for t in range(shape[0]):
        out[t] = np.sqrt(h) * z[t]
        h = omega + alpha * out[t] ** 2 + beta * h
    return out


def regime_noise(rng, shape, ratio):
    """Two-state Markov-switching variance, mean 0 (Hamilton 1989), scaled to overall variance 1."""
    p00, p11 = REGIME_STAYS
    share1 = (1 - p00) / (2 - p00 - p11)
    sd = np.array([1.0, ratio]) / math.sqrt((1 - share1) + share1 * ratio**2)
    states = np.empty(shape[0], dtype=int)
    states[0] = int(rng.random() < share1)
    u = rng.random(shape[0])
    for t in range(1, shape[0]):
        stay = p11 if states[t - 1] else p00
        states[t] = states[t - 1] if u[t] < stay else 1 - states[t - 1]
    scale = sd[states].reshape(-1, *([1] * (len(shape) - 1)))
    return scale * rng.standard_normal(shape)


DCC_GARCH = {"alpha": 0.10, "beta": 0.85}  # Each asset's own GARCH(1,1), as in Engle 2002's simulations (sec. 5).


def dcc_noise(rng, shape, a):
    """DCC(1,1) correlated shocks (Engle 2002 eq. 23, S equicorrelated at 0.3) through each asset's GARCH(1,1),
    unconditional variance 1. The GARCH step is needed: DCC's first step fits it, and without volatility
    clustering that step is refused, so no DCC could be fitted (BUILD_LOG Stage 3)."""
    from ..fitting import dcc_simulate
    k = shape[1]
    s = np.full((k, k), CORRELATION_LEVEL)
    np.fill_diagonal(s, 1.0)
    eps, _ = dcc_simulate(rng.standard_normal(shape), s, a, CORRELATION_PERSISTENCE - a, s)
    alpha, beta = DCC_GARCH["alpha"], DCC_GARCH["beta"]
    h = np.ones(k)
    out = np.empty(shape)
    for t in range(shape[0]):
        out[t] = np.sqrt(h) * eps[t]
        h = (1 - alpha - beta) + alpha * out[t] ** 2 + beta * h
    return out


def arfima_noise(rng, n: int, d: float) -> np.ndarray:
    """ARFIMA(0, d, 0) with unit innovations through its MA(infinity) weights psi_j = Gamma(j+d) / (Gamma(j+1)
    Gamma(d)), truncated after n + burn terms, burn = n; scaled to variance 1 using the process variance
    Gamma(1-2d) / Gamma(1-d)^2 (the fractional-noise spectral density, Robinson 1995 eq. 1.3 with a = b = 1)."""
    from scipy import special
    burn = n
    k = np.arange(1, n + burn)
    psi = np.concatenate([[1.0], np.exp(special.gammaln(k + d) - special.gammaln(k + 1) - special.gammaln(d))])
    x = np.convolve(rng.standard_normal(n + burn), psi)[:n + burn][burn:]
    return x / math.sqrt(math.exp(special.gammaln(1 - 2 * d) - 2 * special.gammaln(1 - d)))


def long_memory_noise(rng, shape, d):
    """Long-memory volatility: noise = z exp(h/2), h = LOGVOL_SD * ARFIMA(0, d, 0) (stated design, L2), scaled to
    variance 1 (E exp(h) = exp(LOGVOL_SD^2 / 2)). |noise| then has long memory with the same d."""
    h = LOGVOL_SD * arfima_noise(rng, shape[0], d)
    z = rng.standard_normal(shape)
    return z * np.exp(h / 2).reshape(-1, *([1] * (len(shape) - 1))) / math.exp(LOGVOL_SD**2 / 4)


def t_noise(rng, shape, dof):
    return rng.standard_t(dof, shape) * math.sqrt((dof - 2) / dof)


def linked_noise(rng, shape, factor_sd):
    """As mc_standard's linked_assets, with the factor sd graded; the signal leans on the loadings."""
    loadings = rng.standard_normal(shape[1]) * LINKED["loading_sd"]
    factor = rng.standard_normal(shape[0]) * factor_sd
    tilt = LINKED["signal_loading"]
    signal = tilt * loadings / LINKED["loading_sd"] + math.sqrt(1 - tilt**2) * rng.standard_normal(shape)
    return signal, np.outer(factor, loadings) + rng.standard_normal(shape)


# ------------------------------------------------------------------------------------------ datasets
def shape_of(family: str, kind: str, strength) -> tuple[int, ...]:
    if family == "few_assets_graded":
        return (MULTI_ROWS, int(strength))
    if family == "linked_assets_graded":
        return (MULTI_ROWS, 200)
    if family == "moving_correlation":  # 500 rows: at 250 the per-asset GARCH step is often refused.
        return (PATH_ROWS, CORRELATION_ASSETS)
    if family == "long_memory":
        return (LONG_ROWS,)
    if kind == "panel":
        return (MULTI_ROWS, PANEL_STOCKS)
    return (PATH_ROWS,)


def make(family: str, strength, version: str, kind: str, rng: np.random.Generator) -> KnownData:
    spec = FAMILIES[family]
    if kind not in spec["kinds"] or strength not in spec["strengths"] or version not in ("no_edge", "planted"):
        raise ValueError(f"unknown family request {(family, strength, version, kind)}")
    shape = shape_of(family, kind, strength)
    two_d = shape if len(shape) == 2 else (shape[0], 1)
    if family == "slow_signals_graded":
        if kind == "panel":
            w, rest = math.sqrt(TRAIT_SHARE), math.sqrt(1 - TRAIT_SHARE)
            signal = w * rng.standard_normal(shape[1]) + rest * _ar1(rng, shape, strength)
            noise = w * rng.standard_normal(shape[1]) + rest * _ar1(rng, shape, strength)
        else:
            signal, noise = _ar1(rng, shape, strength), _ar1(rng, shape, strength)
    elif family == "linked_assets_graded":
        signal, noise = linked_noise(rng, shape, strength)
    else:
        signal = rng.standard_normal(shape)
        maker: Callable = {"clustering": garch_noise, "regimes": regime_noise, "moving_correlation": dcc_noise,
                           "fat_tails_graded": t_noise, "long_memory": long_memory_noise,
                           "few_assets_graded": lambda r, s, _: r.standard_normal(s)}[
            family]
        noise = maker(rng, two_d, strength).reshape(shape)
    edge = spec["planted"][kind] if version == "planted" else 0.0
    return KnownData(kind, f"{family}@{strength}", version, signal, edge * signal + noise, true_edge(edge, shape))


# ------------------------------------------------------------------------------------------ measuring
def _repetition(method, family, strength, version, kind, rng, k):
    return float(method(make(family, strength, version, kind, rng), rng))


def measure(method, family: str, strength, kind: str, measure_name: str, *, runs: int, master_seed: int,
            workers: int) -> Measured:
    """False alarms (no-edge) or power (planted), as mc_standard's measure_false_alarm / measure_power."""
    version = "no_edge" if measure_name == "false_alarm" else "planted"
    run = run_repetitions(partial(_repetition, method, family, strength, version, kind), master_seed=master_seed,
                          namespace=f"{measure_name}/{kind}/{family}/{strength}", count=runs, workers=workers,
                          max_failed_share=1.0, guard=None)
    events = int(np.sum(run.values <= ALPHA)) if run.completed else 0
    gate = gate_rate(events, max(run.completed, 1), measure=measure_name,
                     nominal=ALPHA if measure_name == "false_alarm" else None)
    return Measured(gate, run.failed, first_failure=run.failures[0]["reason"][:300] if run.failures else None)


MAGNITUDE_RUNS = 200  # Datasets per family and strength for the magnitude calibration (its median and 5-95% range).


def _magnitude_repetition(family, strength, kind, rng, k):
    """The S11 magnitude measured by selection.diagnose on one no-edge dataset (NaN when its fit is refused)."""
    import importlib
    D = importlib.import_module("mc_generators.selection.diagnose")  # The module, not the function.
    from .common import business_dates
    data = make(family, strength, "no_edge", kind, rng)
    answer = data.answer.reshape(data.answer.shape[0], -1)
    if kind == "price_path":
        answer = answer * PATH_SCALE
    dates = business_dates(answer.shape[0])
    signal = data.signal.reshape(answer.shape[0], -1)
    td = D.train_data(answer, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[], kind=kind,
                      signal=signal, hold_rows=1, nw_lag=1)
    feature = FEATURE_OF[family]
    test = {"fat_tails": D.fat_tails, "clustering": D.clustering, "few_assets": D.few_assets,
            "slow_signal": D.slow_signal, "long_memory": D.long_memory,
            "regimes": lambda d: D.FeatureTest("regimes", "tested", "", "", magnitude=max(
                D.regime_lr(x, int(rng.integers(0, 2**31 - 1)))["sd_ratio"] for _, x in d.series())),
            "moving_correlation": lambda d: D.moving_correlation(d, master_seed=0, with_p_value=False),
            "linked_assets": lambda d: D.FeatureTest("linked_assets", "tested", "", "",
                                                     magnitude=D.mean_squared_correlation(d.returns))}[feature]
    result = test(td)
    return float("nan") if result.magnitude is None else float(result.magnitude)


def magnitudes(family: str, strength, kind: str, *, runs: int, master_seed: int, workers: int) -> dict:
    """Where each graded strength sits on the diagnose magnitude scale (S11 <-> S12), on no-edge data."""
    run = run_repetitions(partial(_magnitude_repetition, family, strength, kind), master_seed=master_seed,
                          namespace=f"magnitude/{kind}/{family}/{strength}", count=runs, workers=workers,
                          max_failed_share=1.0, guard=None)
    v = run.values[np.isfinite(run.values)] if run.completed else np.array([])
    return {"family": family, "kind": kind, "strength": strength, "feature": FEATURE_OF[family],
            "magnitude_median": float(np.median(v)) if v.size else None,
            "magnitude_p05": float(np.quantile(v, 0.05)) if v.size else None,
            "magnitude_p95": float(np.quantile(v, 0.95)) if v.size else None,
            "measured": int(v.size), "not_measured": int(runs - v.size),
            "first_failure": run.failures[0]["reason"][:300] if run.failures else None}


def cells() -> list[tuple[str, str, object]]:
    return [(f, kind, s) for f, spec in FAMILIES.items() for kind in spec["kinds"] for s in spec["strengths"]]


_ = SLOW_PHI  # mc_standard's slow family sits at phi = 0.98, one of the graded strengths.
