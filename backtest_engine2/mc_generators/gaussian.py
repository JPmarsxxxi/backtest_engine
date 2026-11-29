"""Multi-asset geometric Brownian motion, exact on the grid (SPEC 5.1 `gbm`).

Simulating: log returns are i.i.d. N(drift, Sigma) per step, built as drift + A z with A A' = Sigma
(P3, P5). Cholesky when Sigma is positive definite; the stated eigen route when it is singular (P6).
Fitting: the sample mean of log returns and the unbiased sample covariance (Press III.7; Merton 1980
App. A). Weighted (S10): the weighted mean and the weighted covariance with the unbiased reliability-weight
divisor V1 - V2/V1 (V1 = sum w, V2 = sum w^2), which is the maximiser of the weighted normal likelihood up
to that divisor and equals the unweighted estimate when the weights are equal. The drift is the log drift
per step. Its standard error is sd / sqrt(rows), which equals
sigma / sqrt(total span) and does not shrink with finer sampling (P11).
"""
from __future__ import annotations

import numpy as np

from .base import (UNCERTAINTY, ModelFitted, check_weights, make_card, prepare, require, uncertainty_text,
                   weights_record, weights_text)
from .fitting import SINGULAR_ROUTES, factor_covariance


def weighted_mean_cov(values: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and unbiased weighted covariance (divisor V1 - V2/V1). Equal weights give the sample
    mean and np.cov(ddof=1)."""
    v1, v2 = float(w.sum()), float(np.sum(w**2))
    mean = (w[:, None] * values).sum(axis=0) / v1
    centred = values - mean
    cov = (centred * w[:, None]).T @ centred / (v1 - v2 / v1)
    return mean, np.atleast_2d(cov)


def _estimate(values: np.ndarray, singular_route: str, weights: np.ndarray | None = None) -> dict:
    if weights is None:
        drift = values.mean(axis=0)
        cov = np.atleast_2d(np.cov(values, rowvar=False, ddof=1))
    else:
        drift, cov = weighted_mean_cov(values, weights)
    factor = factor_covariance(cov, singular_route=singular_route, what="covariance of log returns")
    return {"drift": drift, "covariance": cov, "factor": factor}


def _drift_text(drift: np.ndarray, se: np.ndarray) -> str:
    ratio = np.abs(se / np.where(drift == 0, np.nan, drift))
    if drift.size <= 3:
        listed = ", ".join(f"{d:.3g} (SE {s:.2g})" for d, s in zip(drift, se))
        return f"log drift per step {listed}"
    return (f"log drift per step has standard errors from {se.min():.2g} to {se.max():.2g}; "
            f"the median SE is {np.nanmedian(ratio):.2g} times the drift's size")


class Gbm:
    """Settings, all stated: `parameter_uncertainty` ('fixed' or 'refit_per_path') and
    `singular_covariance` ('refuse' or 'eigen', used only when the covariance is singular)."""

    name = "gbm"

    def __init__(self, *, parameter_uncertainty: str, singular_covariance: str):
        self.settings = {"parameter_uncertainty": require("parameter_uncertainty", parameter_uncertainty, UNCERTAINTY),
                         "singular_covariance": require("singular_covariance", singular_covariance, SINGULAR_ROUTES)}

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedGbm":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=3)
        values = data.values
        n = values.shape[0]
        w = check_weights(weights, n)
        params = _estimate(values, self.settings["singular_covariance"], w)
        sd = np.sqrt(np.diag(params["covariance"]))
        centred = values - params["drift"]
        if w is None:
            drift_se = sd / np.sqrt(n)
            variance_se = np.std(centred**2, axis=0, ddof=1) / np.sqrt(n)
        else:  # var(sum w x / sum w) = sum w^2 var(x) / (sum w)^2 for independent rows.
            shrink = np.sqrt(np.sum(w**2)) / w.sum()
            drift_se = sd * shrink
            variance_se = np.sqrt(np.diag(weighted_mean_cov(centred**2, w)[1])) * shrink
        record = {
            "method": ("sample mean and unbiased sample covariance of log returns (Press III.7, Merton 1980 App. A)"
                       if w is None else "weighted mean and unbiased weighted covariance of log returns (S10)"),
            "drift_log_per_step": params["drift"].tolist(),
            "drift_se": drift_se.tolist(),
            "drift_se_note": "sd/sqrt(rows) = sigma/sqrt(total span): fixed by the span of the data, not the "
                             "number of rows (Merton 1980, A.2-A.3)",
            "arithmetic_drift_per_step": (params["drift"] + sd**2 / 2).tolist(),
            "arithmetic_drift_note": "mu in dS/S = mu dt + sigma dW, i.e. log drift + sigma^2/2 (P4)",
            "covariance": params["covariance"].tolist(),
            "variance_se_robust": variance_se.tolist(),
            "factor": params["factor"].to_dict(),
            "n_dates": n,
            "weights": weights_record(w, n),
        }
        card = self._card(data.time_step, data.learning_window, params, drift_se, w)
        return FittedGbm(params=params, n_fit_dates=n, weights=w, card=card, fit_record=record,
                         n_assets=values.shape[1], settings=self.settings)

    def direct(self, *, drift, covariance, time_step: str) -> "FittedGbm":
        """A stated model: log drift per step (vector) and covariance of log returns per step."""
        drift = np.atleast_1d(np.asarray(require("drift", drift), dtype=float))
        cov = np.atleast_2d(np.asarray(require("covariance", covariance), dtype=float))
        factor = factor_covariance(cov, singular_route=self.settings["singular_covariance"], what="covariance")
        params = {"drift": drift, "covariance": cov, "factor": factor}
        card = self._card(require("time_step", time_step), None, params, None)
        record = {"method": "stated directly", "drift_log_per_step": drift.tolist(), "covariance": cov.tolist(),
                  "factor": factor.to_dict()}
        return FittedGbm(params=params, n_fit_dates=None, card=card, fit_record=record, n_assets=drift.size,
                         settings=self.settings)

    def _card(self, time_step, window, params, drift_se, weights=None):
        factor = params["factor"]
        disc = "exact on the grid (P5): i.i.d. normal log returns per row"
        if factor.method != "cholesky":
            disc += f"; covariance singular, eigen route, rank {factor.rank} of {params['covariance'].shape[0]} (P6)"
        bias = ("Normal increments understate tails (V3) and have no volatility clustering (P9). "
                + uncertainty_text(self.settings).capitalize() + ".")
        if drift_se is not None:
            bias += (" The drift is barely pinned down: " + _drift_text(params["drift"], drift_se)
                     + "; any result that depends on drift rests on it (P11, L6).")
        bias += weights_text(weights)
        return make_card("gbm", self.settings, time_step=time_step, discretization=disc, known_bias=bias,
                         learning_window=window)


class FittedGbm(ModelFitted):
    name = Gbm.name

    def _simulate(self, params, rng, n_steps):
        factor = params["factor"].matrix
        return params["drift"] + rng.standard_normal((n_steps, factor.shape[1])) @ factor.T

    def _refit(self, values):
        return _estimate(values, self.settings["singular_covariance"], self.weights)
