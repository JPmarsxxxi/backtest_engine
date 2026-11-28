"""Merton's jump-diffusion, exact at fixed dates (SPEC 5.1 `merton_jump`).

Model per step and asset (Merton 1976 eq. 3 in log form; Press 1967 II.1):
    log return = m + diffusion + sum_{k=1}^{N} Y_k,  N ~ Poisson(lambda),  Y_k ~ N(theta, s2^2),
with diffusion ~ N(0, Sigma) across assets. Exact: N is drawn per step, and given N the jump sum is
N(N theta, N s2^2) (P8; Glasserman 3.5.1).

Drift (P8, SPEC section 4) is stated as one of:
- `log_drift`: m itself;
- `expected_return`: Merton's alpha (eq. 2, compensated), with m = alpha - sigma^2/2 - lambda k and
  k = exp(theta + s2^2/2) - 1.

Jumps across assets (SPEC section 4): `independent` (Merton's hypothesis, sec. 3) or `common` (Press
III: market-wide jumps at rate gamma with sizes N(mu_c, Sigma_c), plus per-asset jumps). `common` can be
stated directly and simulated; fitting it is refused, because Press III gives the cumulant equations but
says only that they "may be solved numerically", with no algorithm or rule for choosing among roots.

Fitting (`independent` only) matches each asset's first four cumulants as Press does (II.9-II.13). In
Press's model the mean change is lambda theta with no separate drift, so the fitted log drift m is 0.
The diffusion's cross-asset covariances are the sample covariances, because independent jumps add
nothing to them (INFERENCE from P3 and Merton sec. 3). A negative variance or no admissible root is
refused, never zeroed (P12).

Weighted (S10): the cumulants come from weighted raw moments, the diffusion covariances are the weighted
covariances (`gaussian.weighted_mean_cov`), and the delta-method errors use the weighted moments' covariance,
sum w^2 / (sum w)^2 times the weighted covariance of the powers. Equal weights give the unweighted fit.
"""
from __future__ import annotations

import numpy as np

from .base import (UNCERTAINTY, FitRefused, ModelFitted, check_weights, make_card, prepare, require,
                   uncertainty_text, weights_record, weights_text)
from .fitting import (SINGULAR_ROUTES, factor_covariance, numeric_jacobian, press_solve, sample_cumulants)
from .gaussian import weighted_mean_cov

DEPENDENCE = ("independent", "common")
DRIFT_FORMS = ("expected_return", "log_drift")


def _solve_asset(column: np.ndarray, row_weights: np.ndarray | None = None) -> dict:
    k = sample_cumulants(column, row_weights)
    return press_solve(*k)


def _params_from_moments(moments: np.ndarray) -> np.ndarray:
    """(lambda, theta, s1^2, s2^2) from the first four raw moments (for the delta method)."""
    m1, m2, m3, m4 = moments
    k = (m1, m2 - m1**2, m3 - 3 * m1 * m2 + 2 * m1**3, m4 - 4 * m1 * m3 - 3 * m2**2 + 12 * m1**2 * m2 - 6 * m1**4)
    out = press_solve(*k)
    return np.array([out["lambda"], out["theta"], out["sigma1_sq"], out["sigma2_sq"]])


def _delta_method_se(column: np.ndarray, row_weights: np.ndarray | None = None) -> list[float] | None:
    """Robust SEs of the cumulant estimators by the delta method on the sample moments (Press notes the
    estimators are smooth functions of sample moments and asymptotically normal, sec. II.3)."""
    powers = np.column_stack([column**r for r in (1, 2, 3, 4)])
    if row_weights is None:
        moments = powers.mean(axis=0)
        cov = np.cov(powers, rowvar=False) / column.size
    else:
        moments, cov = weighted_mean_cov(powers, row_weights)
        cov = cov * np.sum(row_weights**2) / row_weights.sum() ** 2
    try:
        jac = numeric_jacobian(_params_from_moments, moments, relative=1e-6)
    except FitRefused:
        return None
    return [float(v) for v in np.sqrt(np.maximum(np.diag(jac @ cov @ jac.T), 0.0))]


def _k(theta, s2_sq):
    return np.exp(theta + s2_sq / 2) - 1


def _estimate(values: np.ndarray, settings: dict, row_weights: np.ndarray | None = None) -> dict:
    n, assets = values.shape
    per_asset = [_solve_asset(values[:, i], row_weights) for i in range(assets)]
    lam = np.array([p["lambda"] for p in per_asset])
    theta = np.array([p["theta"] for p in per_asset])
    s1 = np.array([p["sigma1_sq"] for p in per_asset])
    s2 = np.array([p["sigma2_sq"] for p in per_asset])
    cov = (np.atleast_2d(np.cov(values, rowvar=False, ddof=1)) if row_weights is None
           else weighted_mean_cov(values, row_weights)[1].copy())
    cov[np.diag_indices(assets)] = s1  # The diffusion's own variance; off-diagonals as observed.
    factor = factor_covariance(cov, singular_route=settings["singular_covariance"],
                               what="diffusion covariance (fitted variances, sample covariances)")
    return {"m": np.zeros(assets), "lambda": lam, "theta": theta, "s2_sq": s2, "diffusion_cov": cov,
            "factor": factor, "common": None}


class MertonJump:
    """Settings, all stated: `jump_dependence` ('independent' or 'common'), `drift_form`
    ('expected_return' or 'log_drift'), `parameter_uncertainty`, and `singular_covariance`."""

    name = "merton_jump"

    def __init__(self, *, jump_dependence: str, drift_form: str, parameter_uncertainty: str, singular_covariance: str):
        self.settings = {"jump_dependence": require("jump_dependence", jump_dependence, DEPENDENCE),
                         "drift_form": require("drift_form", drift_form, DRIFT_FORMS),
                         "parameter_uncertainty": require("parameter_uncertainty", parameter_uncertainty, UNCERTAINTY),
                         "singular_covariance": require("singular_covariance", singular_covariance, SINGULAR_ROUTES)}

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedMerton":
        if self.settings["jump_dependence"] == "common":
            raise FitRefused("unsupported", "Fitting market-wide jumps has no usable source: Press III gives the "
                             "cumulant equations but no solution method or root rule.", "common",
                             "jump_dependence='independent', or state a common-jump model with direct()")
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=5)
        w = check_weights(weights, data.values.shape[0])
        params = _estimate(data.values, self.settings, w)
        sigma_sq = np.diag(params["diffusion_cov"])
        alpha = params["m"] + sigma_sq / 2 + params["lambda"] * _k(params["theta"], params["s2_sq"])
        record = {"method": "Press (1967) four-cumulant match per asset (II.9-II.13); no separate diffusion drift",
                  "jump_rate_lambda": params["lambda"].tolist(), "jump_mean_theta": params["theta"].tolist(),
                  "jump_variance_s2_sq": params["s2_sq"].tolist(), "diffusion_variance": sigma_sq.tolist(),
                  "diffusion_covariance": params["diffusion_cov"].tolist(), "factor": params["factor"].to_dict(),
                  "log_drift_m": params["m"].tolist(), "expected_return_alpha": alpha.tolist(),
                  "sample_cumulants": sample_cumulants(data.values, w).tolist(),
                  "se_delta_method": [_delta_method_se(data.values[:, i], w) for i in range(data.values.shape[1])],
                  "se_order": ["lambda", "theta", "s1_sq", "s2_sq"],
                  "n_dates": data.values.shape[0], "weights": weights_record(w, data.values.shape[0])}
        card = self._card(data.time_step, data.learning_window, params, fitted=True, weights=w)
        return FittedMerton(params=params, n_fit_dates=data.values.shape[0], weights=w, card=card,
                            fit_record=record, n_assets=data.values.shape[1], settings=self.settings)

    def direct(self, *, drift, diffusion_covariance, jump_rate, jump_mean, jump_sd, time_step: str,
               common_rate=None, common_mean=None, common_covariance=None) -> "FittedMerton":
        """A stated model. `drift` is read in the stated `drift_form`. Common jumps need all three
        common_* values, and only with jump_dependence='common'."""
        cov = np.atleast_2d(np.asarray(require("diffusion_covariance", diffusion_covariance), dtype=float))
        assets = cov.shape[0]
        vec = lambda name, v: np.broadcast_to(np.asarray(require(name, v), dtype=float), (assets,)).copy()
        lam, theta, sd = vec("jump_rate", jump_rate), vec("jump_mean", jump_mean), vec("jump_sd", jump_sd)
        if np.any(lam < 0) or np.any(sd < 0):
            raise FitRefused("bad_setting", "Jump rates and sizes' sd must be >= 0.", {"rate": lam, "sd": sd}, ">= 0")
        common = None
        if self.settings["jump_dependence"] == "common":
            c_cov = np.atleast_2d(np.asarray(require("common_covariance", common_covariance), dtype=float))
            common = {"rate": float(require("common_rate", common_rate)),
                      "mean": vec("common_mean", common_mean), "cov": c_cov,
                      "factor": factor_covariance(c_cov, singular_route=self.settings["singular_covariance"],
                                                  what="common jump covariance")}
        elif any(v is not None for v in (common_rate, common_mean, common_covariance)):
            raise FitRefused("bad_setting", "Common jumps were given but jump_dependence is 'independent'.",
                             "common_*", None)
        s2_sq = sd**2
        given = vec("drift", drift)
        if self.settings["drift_form"] == "expected_return":
            m = given - np.diag(cov) / 2 - lam * _k(theta, s2_sq)
            if common:
                m = m - common["rate"] * _k(common["mean"], np.diag(common["cov"]))
        else:
            m = given
        params = {"m": m, "lambda": lam, "theta": theta, "s2_sq": s2_sq, "diffusion_cov": cov,
                  "factor": factor_covariance(cov, singular_route=self.settings["singular_covariance"],
                                              what="diffusion covariance"), "common": common}
        record = {"method": "stated directly", "log_drift_m": m.tolist(), "stated_drift": given.tolist(),
                  "drift_form": self.settings["drift_form"], "jump_rate_lambda": lam.tolist(),
                  "jump_mean_theta": theta.tolist(), "jump_sd": sd.tolist(),
                  "common": None if not common else {"rate": common["rate"], "mean": common["mean"].tolist(),
                                                     "covariance": common["cov"].tolist()}}
        return FittedMerton(params=params, n_fit_dates=None,
                            card=self._card(require("time_step", time_step), None, params, fitted=False),
                            fit_record=record, n_assets=assets, settings=self.settings)

    def _card(self, time_step, window, params, *, fitted: bool, weights=None):
        form = self.settings["drift_form"]
        drift = ("drift stated as Merton's expected return alpha (compensated, eq. 2)" if form == "expected_return"
                 else "drift stated as the log drift m of the diffusion part")
        bias = (f"No volatility clustering (P9); {drift}. " + uncertainty_text(self.settings).capitalize() + ".")
        if fitted:
            bias += (" Fitted the Press way (no separate drift; the mean log return is lambda*theta). The jump rate "
                     "is poorly pinned down: Press's fitted rates moved a lot between overlapping periods (P12), "
                     f"here lambda per step = {', '.join(f'{v:.3g}' for v in params['lambda'][:5])}"
                     + (" ..." if params["lambda"].size > 5 else "") + ". Fitted tails are heavy but vary widely "
                     "from fit to fit: in the known-answer record, the tail weight of paths from a fitted model was "
                     "within the data's own spread on 12 of 20 seeds (known_answers/RECORD.md), and Press fits are "
                     "often refused for a negative variance at short lengths.")
        bias += weights_text(weights)
        disc = "exact at the grid dates (Merton eq. 3): a Poisson number of jumps per row"
        if params["common"] is not None:
            disc += "; market-wide jumps as in Press III"
        if params["factor"].method != "cholesky":
            disc += f"; diffusion covariance singular, eigen route, rank {params['factor'].rank}"
        return make_card("merton_jump", self.settings, time_step=time_step, discretization=disc, known_bias=bias,
                         learning_window=window)


class FittedMerton(ModelFitted):
    name = MertonJump.name

    def _simulate(self, params, rng, n_steps):
        a = params["factor"].matrix
        assets = a.shape[0]
        out = params["m"] + rng.standard_normal((n_steps, a.shape[1])) @ a.T
        counts = rng.poisson(params["lambda"], (n_steps, assets))
        out += counts * params["theta"] + np.sqrt(counts * params["s2_sq"]) * rng.standard_normal((n_steps, assets))
        common = params["common"]
        if common is not None:
            shared = rng.poisson(common["rate"], n_steps)
            fac = common["factor"].matrix
            out += shared[:, None] * common["mean"] + np.sqrt(shared)[:, None] * (
                rng.standard_normal((n_steps, fac.shape[1])) @ fac.T)
        return out

    def _refit(self, values):
        return _estimate(values, self.settings, self.weights)
