"""Multivariate Student t increments (SPEC 5.1 `student_t`).

Simulating: y = mu + A z / sqrt(W / nu), A A' = Psi, W ~ chi-square(nu), so cov(y) = nu/(nu-2) Psi and
every margin shares one nu (M2; Glasserman 9.3.1). The scale is set so the covariance is the fitted one.
Fitting: maximum likelihood by EM with nu known (Lange, Little, Taylor 1989, A.2-A.3); nu is either
stated (`nu_rule='fixed'`) or fitted by profile likelihood over a grid then a bounded search, with the
whole profile kept (`nu_rule='fit'`). nu <= 2 is refused: there is no covariance to match (M4).
Rows are treated as independent, so days are i.i.d. and there is no clustering.
Weighted (S10): EM on sum w_n l_n (`fitting.t_em` with row weights), nu's profile on the weighted
likelihood, and robust errors from the weighted scores (A = -sum w H_n, B = sum w^2 s_n s_n').
"""
from __future__ import annotations

import numpy as np
from scipy import special

from .base import (UNCERTAINTY, FitRefused, ModelFitted, check_weights, make_card, prepare, require,
                   require_positive, uncertainty_text, weights_record, weights_text)
from .fitting import factor_covariance, fit_nu_profile, numeric_jacobian, sandwich, t_em

NU_RULES = ("fit", "fixed")


def _mu_sandwich(y: np.ndarray, mu: np.ndarray, psi: np.ndarray, nu: float, row_weights=None) -> dict:
    """Robust SEs of the mean with the scale and nu held at their fits (the mean is asymptotically
    uncorrelated with them, Lange et al. sec. 1 and App. B)."""
    n, k = y.shape
    inv = np.linalg.inv(psi)
    centred = y - mu
    delta = np.einsum("ij,jk,ik->i", centred, inv, centred)
    w = (nu + k) / (nu + delta)
    projected = centred @ inv
    if row_weights is not None:  # Weighted log-likelihood: each row's score and Hessian times its weight.
        omega = row_weights
        hessian = (2 / (nu + k)) * (projected * (omega * w**2)[:, None]).T @ projected - (omega * w).sum() * inv
        return sandwich(hessian, (omega * w)[:, None] * projected)
    scores = w[:, None] * projected
    hessian = (2 / (nu + k)) * (projected * (w**2)[:, None]).T @ projected - w.sum() * inv
    return sandwich(hessian, scores)


def scale_scores(y: np.ndarray, mu: np.ndarray, psi: np.ndarray, nu: float, *, with_nu: bool) -> np.ndarray:
    """Per-row scores of the t log density in (vech of Psi, lower triangle by rows; then nu if fitted), mean
    held at its fit. With delta = r' Psi^-1 r and G = -Psi^-1 / 2 + (nu + k) / (2 (nu + delta)) Psi^-1 r r'
    Psi^-1: d/dPsi_ii = G_ii, d/dPsi_ij = 2 G_ij (i > j, symmetric Psi), and d/dnu = [digamma((nu+k)/2) -
    digamma(nu/2) - k/nu - log(1 + delta/nu) + (nu + k) delta / (nu (nu + delta))] / 2. Checked against
    numerical differentiation of the log density in the tests."""
    n, k = y.shape
    inv = np.linalg.inv(psi)
    centred = y - mu
    projected = centred @ inv  # Rows are (Psi^-1 r)'.
    delta = np.einsum("ij,ij->i", projected, centred)
    w = (nu + k) / (nu + delta)
    rows, cols = np.tril_indices(k)
    g = -0.5 * inv[rows, cols][None, :] + 0.5 * w[:, None] * projected[:, rows] * projected[:, cols]
    g = g * np.where(rows == cols, 1.0, 2.0)[None, :]
    if not with_nu:
        return g
    d_nu = 0.5 * (special.digamma((nu + k) / 2) - special.digamma(nu / 2) - k / nu - np.log1p(delta / nu)
                  + (nu + k) * delta / (nu * (nu + delta)))
    return np.column_stack([g, d_nu])


def _scale_errors(y: np.ndarray, mu: np.ndarray, psi: np.ndarray, nu: float, *, with_nu: bool,
                  row_weights=None) -> dict:
    """SEs of the scale matrix (and nu when fitted), mean held at its fit: the expected information is block
    diagonal between the mean and (scale, nu) (Lange et al. 1989, App. B, Prop. 2). The Hessian is the
    numerical derivative of the summed score, as Lange et al. sec. 3 compute the observed information; the
    robust form is the sandwich with per-row score outer products (V9). Data are rescaled per asset first."""
    n, k = y.shape
    rows, cols = np.tril_indices(k)
    names = [f"psi_{i}{j}" for i, j in zip(rows, cols)] + (["nu"] if with_nu else [])
    if len(names) >= n:
        return {"se": None, "se_observed_information": None,
                "note": f"not computed: {len(names)} scale parameters for {n} rows, so the information is singular"}
    s = np.sqrt(np.diag(psi))
    ys, mus, psis = y / s, mu / s, psi / np.outer(s, s)
    theta = np.concatenate([psis[rows, cols]] + ([[nu]] if with_nu else []))

    def unpack(t):
        m = np.zeros((k, k))
        m[rows, cols] = t[:rows.size]
        m = m + np.tril(m, -1).T
        return m, (t[-1] if with_nu else nu)

    omega = np.ones(n) if row_weights is None else row_weights

    def total(t):
        m, v = unpack(t)
        return (omega[:, None] * scale_scores(ys, mus, m, v, with_nu=with_nu)).sum(axis=0)

    scores = omega[:, None] * scale_scores(ys, mus, psis, nu, with_nu=with_nu)
    hessian = numeric_jacobian(total, theta, relative=1e-5)
    robust = sandwich(hessian, scores)
    back = np.concatenate([s[rows] * s[cols]] + ([[1.0]] if with_nu else []))  # Undo the rescaling.
    try:
        observed = np.sqrt(np.diag(np.linalg.inv(-(hessian + hessian.T) / 2))) * back
    except np.linalg.LinAlgError:
        observed = None
    se = None if robust["se"] is None else dict(zip(names, map(float, robust["se"] * back)))
    return {"se": se, "se_observed_information": None if observed is None else dict(zip(names, map(float, observed))),
            "note": robust["note"] + "; mean held at its fit (block diagonal, Lange et al. App. B)"
                    + ("" if with_nu else "; nu stated, so not estimated")}


def _estimate(values: np.ndarray, settings: dict, row_weights: np.ndarray | None = None) -> dict:
    n, k = values.shape
    if n <= k + 1:
        raise FitRefused("too_few_dates", "The t likelihood needs more dates than assets.", {"dates": n, "assets": k},
                         f"more than {k + 1} dates")
    if settings["nu_rule"] == "fixed":
        nu = settings["nu"]
        mu, psi, loglik, iterations = t_em(values, nu, row_weights=row_weights)
        profile = None
    else:
        warm = {}

        def loglik_at(nu):
            start = warm.get("start")
            mu, psi, ll, _ = t_em(values, nu, tol=1e-9, start=start, row_weights=row_weights)
            warm["start"] = (mu, psi)
            return ll

        profile = fit_nu_profile(loglik_at, what="multivariate t")
        nu = profile["nu_hat"]
        mu, psi, loglik, iterations = t_em(values, nu, row_weights=row_weights)
    if nu <= 2:
        raise FitRefused("constraint", "nu <= 2, so the covariance does not exist.", nu, "nu > 2")
    cov = nu / (nu - 2) * psi
    factor = factor_covariance(psi, singular_route="refuse", what="t scale matrix")
    return {"mu": mu, "psi": psi, "nu": nu, "covariance": cov, "factor": factor, "loglik": loglik,
            "em_iterations": iterations, "profile": profile}


class StudentT:
    """Settings, all stated: `nu_rule` ('fit' or 'fixed'), `nu` (the value if fixed, else None) and
    `parameter_uncertainty` ('fixed' or 'refit_per_path'). nu = 4 is not a default (M4)."""

    name = "student_t"

    def __init__(self, *, nu_rule: str, nu, parameter_uncertainty: str):
        rule = require("nu_rule", nu_rule, NU_RULES)
        if rule == "fixed":
            nu = require_positive("nu", nu)
            if nu <= 2:
                raise FitRefused("constraint", "nu <= 2 has no covariance.", nu, "nu > 2")
        elif nu is not None:
            raise FitRefused("bad_setting", "nu is fitted under nu_rule='fit'; pass nu=None.", nu, None)
        self.settings = {"nu_rule": rule, "nu": nu,
                         "parameter_uncertainty": require("parameter_uncertainty", parameter_uncertainty,
                                                          UNCERTAINTY)}

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedStudentT":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=3)
        w = check_weights(weights, data.values.shape[0])
        params = _estimate(data.values, self.settings, w)
        mu_errors = _mu_sandwich(data.values, params["mu"], params["psi"], params["nu"], w)
        scale_errors = _scale_errors(data.values, params["mu"], params["psi"], params["nu"],
                                     with_nu=self.settings["nu_rule"] == "fit", row_weights=w)
        record = {"method": "EM with nu known (Lange et al. A.2-A.3)"
                            + ("; nu by profile likelihood over a grid, then a bounded search" if
                               self.settings["nu_rule"] == "fit" else "; nu stated"),
                  "nu": params["nu"], "mu": params["mu"].tolist(), "mu_se_robust": _list(mu_errors["se"]),
                  "mu_se_note": mu_errors["note"], "scale_psi": params["psi"].tolist(),
                  "covariance": params["covariance"].tolist(), "loglik": params["loglik"],
                  "em_iterations": params["em_iterations"], "nu_profile": params["profile"],
                  "scale_se_robust": scale_errors["se"],
                  "scale_se_observed_information": scale_errors["se_observed_information"],
                  "scale_se_note": scale_errors["note"],
                  "n_dates": data.values.shape[0], "weights": weights_record(w, data.values.shape[0])}
        card = self._card(data.time_step, data.learning_window, params, w)
        return FittedStudentT(params=params, n_fit_dates=data.values.shape[0], weights=w, card=card,
                              fit_record=record, n_assets=data.values.shape[1], settings=self.settings)

    def direct(self, *, mean, covariance, time_step: str) -> "FittedStudentT":
        """A stated model: mean and covariance of log returns per step; nu comes from the settings."""
        if self.settings["nu_rule"] != "fixed":
            raise FitRefused("bad_setting", "A stated model needs nu_rule='fixed' and a stated nu.", "fit", "fixed")
        nu = self.settings["nu"]
        mu = np.atleast_1d(np.asarray(require("mean", mean), dtype=float))
        cov = np.atleast_2d(np.asarray(require("covariance", covariance), dtype=float))
        psi = cov * (nu - 2) / nu
        params = {"mu": mu, "psi": psi, "nu": nu, "covariance": cov, "profile": None,
                  "factor": factor_covariance(psi, singular_route="refuse", what="t scale matrix")}
        record = {"method": "stated directly", "nu": nu, "mu": mu.tolist(), "covariance": cov.tolist()}
        return FittedStudentT(params=params, n_fit_dates=None, card=self._card(require("time_step", time_step), None,
                                                                               params),
                              fit_record=record, n_assets=mu.size, settings=self.settings)

    def _card(self, time_step, window, params, weights=None):
        bias = (f"One tail index for every asset (nu = {params['nu']:.3g}), no skew and no volatility clustering "
                "(M2, M4). " + uncertainty_text(self.settings).capitalize() + ".")
        profile = params.get("profile")
        if profile:
            low, high = profile["profile_interval_95"]
            bias += f" nu's 95% profile interval on the grid: {low:.3g} to {high:.3g}."
            if profile["local_maxima_on_grid"] > 1:
                bias += f" The profile has {profile['local_maxima_on_grid']} local maxima (M4)."
        bias += weights_text(weights)
        return make_card("student_t", self.settings, time_step=time_step,
                         discretization="exact on the grid: i.i.d. multivariate t increments per row",
                         known_bias=bias, learning_window=window)


def _list(values):
    return None if values is None else [float(v) for v in values]


class FittedStudentT(ModelFitted):
    name = StudentT.name

    def _simulate(self, params, rng, n_steps):
        a = params["factor"].matrix
        z = rng.standard_normal((n_steps, a.shape[1])) @ a.T
        w = rng.chisquare(params["nu"], n_steps)
        return params["mu"] + z / np.sqrt(w / params["nu"])[:, None]

    def _refit(self, values):
        return _estimate(values, self.settings, self.weights)

