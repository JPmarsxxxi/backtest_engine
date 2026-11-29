"""Shared pieces of the known-answer record: made-up dates, and the stated settings each generator is
tested with. These settings are test fixtures chosen for the record and logged in BUILD_LOG.md; they are
not defaults and nothing outside the known-answer record reads them."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np


def business_dates(n: int, start: str = "2001-01-01") -> list[str]:
    day = dt.date.fromisoformat(start)
    out = []
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day += dt.timedelta(days=1)
    return out


def window(data) -> dict:
    n = np.asarray(data).shape[0]
    dates = business_dates(n)
    return {"weights": None, "dates": dates, "learning_window": [dates[0], dates[-1]], "sealed_dates": []}


def fit(spec, data):
    return spec.fit(data, **window(data))


GARCH_BASE = dict(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None,
                  start="unconditional", burn_in=500, parameter_uncertainty="fixed")


def spec_for(name: str, **over):
    """The record's stated settings per generator. `over` changes named settings for one measure."""
    from .. import dcc, garch, gaussian, heavy, jumps, panels, regime, resample
    if name == "iid_resample":
        return resample.IidResample()
    if name == "permutation":
        return resample.Permutation()
    if name == "block_bootstrap":
        return resample.BlockBootstrap(**{"method": "stationary", "block_length": 10, **over})
    if name == "gbm":
        return gaussian.Gbm(**{"parameter_uncertainty": "fixed", "singular_covariance": "eigen", **over})
    if name == "student_t":
        return heavy.StudentT(**{"nu_rule": "fit", "nu": None, "parameter_uncertainty": "fixed", **over})
    if name == "merton_jump":
        return jumps.MertonJump(**{"jump_dependence": "independent", "drift_form": "log_drift",
                                   "parameter_uncertainty": "fixed", "singular_covariance": "eigen", **over})
    if name == "garch":
        return garch.Garch(**{**GARCH_BASE, **over})
    if name == "dcc":
        return dcc.Dcc(**{**GARCH_BASE, **over})
    if name == "regime_switch":
        return regime.RegimeSwitch(**{"n_states": 2, "state_law": "normal", "nu": None, "n_starts": 5,
                                      "tolerance": 1e-8, "max_iter": 2000, "start_rule": "kmeans", "start_seed": 1,
                                      "initial_state": "stationary", "parameter_uncertainty": "fixed", **over})
    if name == "panel_date_blocks":
        return panels.PanelDateBlocks(**{"method": "moving", "block_length": 10, **over})
    if name == "panel_stock_resample":
        return panels.PanelStockResample()
    if name == "panel_two_way":
        return panels.PanelTwoWay()
    raise KeyError(name)


# ------------------------------------------------------------------------------------------ made-up inputs
def ar1(rng, n, phi, assets=1):
    out = np.empty((n, assets))
    out[0] = rng.standard_normal(assets)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + math.sqrt(1 - phi**2) * rng.standard_normal(assets)
    return out


def garch_path(rng, n, *, omega=0.05, alpha=0.1, beta=0.85, dof=None, assets=1, burn=500, shocks=None,
               gamma=0.0, negative=True):
    total = n + burn
    if shocks is None:
        z = rng.standard_normal((total, assets)) if dof is None else \
            rng.standard_t(dof, (total, assets)) * math.sqrt((dof - 2) / dof)
    else:
        z = shocks
    h = np.full(z.shape[1], omega / (1 - alpha - gamma / 2 - beta))
    out = np.empty(z.shape)
    for t in range(total):
        out[t] = np.sqrt(h) * z[t]
        ind = out[t] < 0 if negative else out[t] > 0
        h = omega + (alpha + gamma * ind) * out[t] ** 2 + beta * h
    return out[burn:]


def press(rng, n, *, lam=0.3, theta=-0.01, s1=0.004, s2=0.02, assets=1):
    counts = rng.poisson(lam, (n, assets))
    return s1 * rng.standard_normal((n, assets)) + counts * theta + np.sqrt(counts) * s2 * rng.standard_normal((n, assets))


def regime_chain(rng, n, *, stay=(0.99, 0.97), sd=(0.007, 0.02), mu=(5e-4, -8e-4)):
    states = np.zeros(n, dtype=int)
    u = rng.random(n)
    p1 = (1 - stay[1]) / (2 - stay[0] - stay[1])
    states[0] = 0 if u[0] < p1 else 1
    for t in range(1, n):
        states[t] = states[t - 1] if u[t] < stay[states[t - 1]] else 1 - states[t - 1]
    return np.take(mu, states) + np.take(sd, states) * rng.standard_normal(n), states
