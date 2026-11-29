"""Made-up data helpers for tests. Nothing here reads real data."""
from __future__ import annotations

import datetime as dt

import numpy as np


def business_dates(n: int, start: str = "2010-01-04") -> list[str]:
    """n weekday dates from a made-up start, as ISO strings."""
    day = dt.date.fromisoformat(start)
    out = []
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day += dt.timedelta(days=1)
    return out


def fit_kwargs(n: int) -> dict:
    dates = business_dates(n)
    return {"weights": None, "dates": dates, "learning_window": [dates[0], dates[-1]], "sealed_dates": []}


def garch_series(rng: np.random.Generator, n: int, *, omega=0.05, alpha=0.1, beta=0.85, dof=None, assets=1,
                 burn=500) -> np.ndarray:
    """GARCH(1,1) made-up returns with normal or unit-variance t shocks."""
    total = n + burn
    if dof is None:
        z = rng.standard_normal((total, assets))
    else:
        z = rng.standard_t(dof, (total, assets)) * np.sqrt((dof - 2) / dof)
    h = np.full(assets, omega / (1 - alpha - beta))
    out = np.empty((total, assets))
    for t in range(total):
        out[t] = np.sqrt(h) * z[t]
        h = omega + alpha * out[t] ** 2 + beta * h
    return out[burn:]


def correlated_garch(rng: np.random.Generator, n: int, rho, *, omega=(0.01, 0.5), alpha=(0.05, 0.2),
                     beta=(0.94, 0.5), burn=200) -> np.ndarray:
    """Two GARCH(1,1) series with normal shocks correlated by rho (a number or a path of length n), as in
    Engle (2002) sec. 5: one persistent series, one not."""
    total = n + burn
    rho_path = np.concatenate([np.full(burn, np.atleast_1d(rho)[0]), np.broadcast_to(rho, (n,))])
    u = rng.standard_normal((total, 2))
    z = np.column_stack([u[:, 0], rho_path * u[:, 0] + np.sqrt(1 - rho_path**2) * u[:, 1]])
    h = np.array([omega[0] / (1 - alpha[0] - beta[0]), omega[1] / (1 - alpha[1] - beta[1])])
    out = np.empty((total, 2))
    for t in range(total):
        out[t] = np.sqrt(h) * z[t]
        h = np.array(omega) + np.array(alpha) * out[t] ** 2 + np.array(beta) * h
    return out[burn:]
