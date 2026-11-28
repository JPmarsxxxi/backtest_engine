"""Per-asset GARCH(1,1), optional GJR asymmetry, optional AR(1) mean (SPEC 5.1 `garch`).

Model per asset:  r_t = c + phi r_{t-1} + e_t,  e_t = sqrt(h_t) z_t,
                  h_{t+1} = omega + (alpha + gamma I_t) e_t^2 + beta h_t       (V1; GJR eq. 9)
I_t = 1 for positive shocks (as GJR published) or for negative shocks: a stated setting (V4).

Fitting: Gaussian quasi-maximum likelihood, robust (sandwich) standard errors (V9; Bollerslev-
Wooldridge 1992), the variance recursion started at the sample mean of squared residuals (Bollerslev
1986 sec. 5). Refused, never clamped: omega <= 0, a coefficient on its bound, persistence >= 1
(Theorem 1), a GJR fit whose variance can go negative for some shock size (V4), |phi| >= 1.
The fourth-moment condition (Theorem 2) is reported, not refused.

Innovation law (stated, V3, V5): `normal`; `student_t` scaled to variance 1, nu fitted on the
standardized residuals by profile likelihood or stated; `resampled` (whole dates of the fitted
standardized residuals redrawn, Brock et al.'s estimation-based bootstrap).

Start (V8): `unconditional` (the long-run variance and mean) or `last_fitted` (the one-step-ahead
variance after the last fitted date and the last return), plus a stated burn-in that is discarded.
The card reports persistence^burn_in, the share of the start value left.

Weighted (S10): QML maximises sum w_t l_t (Nystrup et al. 2018 eq. 3); robust errors are the sandwich with
A = -sum w_t H_t and B = sum w_t^2 s_t s_t'; nu's profile is weighted the same way; resampled innovations
are drawn with probability proportional to the row's weight (Boudoukh, Richardson, Whitelaw 1998). The
variance recursion still starts at the plain mean of squared residuals (a start value, not an estimate).
With an AR(1) mean the first row has no residual, so its weight is dropped.
"""
from __future__ import annotations

import math

import numpy as np

from .base import (UNCERTAINTY, FitRefused, ModelFitted, check_weights, draw_rows, make_card, prepare, require,
                   require_int, require_positive, row_probabilities, uncertainty_text, weights_record, weights_text)
from .fitting import (at_bounds, checked_minimize, fit_nu_profile, garch_loglik, garch_simulate, numeric_jacobian,
                      sandwich, std_t_logpdf, two_step_covariance)
from mc_standard import mean_error

MEANS = ("constant", "ar1")
ASYMMETRY = ("off", "positive", "negative")
LAWS = ("normal", "student_t", "resampled")
STARTS = ("unconditional", "last_fitted")
NU_RULES = ("fit", "fixed")


# ------------------------------------------------------------------------------------------ settings
def garch_settings(*, mean, asymmetry, innovation, nu_rule, nu, start, burn_in, parameter_uncertainty) -> dict:
    law = require("innovation", innovation, LAWS)
    if law == "student_t":
        rule = require("nu_rule", nu_rule, NU_RULES)
        if rule == "fixed":
            nu = require_positive("nu", nu)
            if nu <= 2:
                raise FitRefused("constraint", "nu <= 2 has no variance to scale to 1.", nu, "nu > 2")
        elif nu is not None:
            raise FitRefused("bad_setting", "nu is fitted under nu_rule='fit'; pass nu=None.", nu, None)
    elif nu_rule is not None or nu is not None:
        raise FitRefused("bad_setting", "nu_rule and nu apply only to innovation='student_t'.",
                         {"nu_rule": nu_rule, "nu": nu}, None)
    else:
        rule = None
    return {"mean": require("mean", mean, MEANS), "asymmetry": require("asymmetry", asymmetry, ASYMMETRY),
            "innovation": law, "nu_rule": rule, "nu": nu, "start": require("start", start, STARTS),
            "burn_in": require_int("burn_in", burn_in, minimum=0),
            "parameter_uncertainty": require("parameter_uncertainty", parameter_uncertainty, UNCERTAINTY)}


def _names(settings: dict) -> list[str]:
    asym = settings["asymmetry"] != "off"
    return (["c"] + (["phi"] if settings["mean"] == "ar1" else []) + ["omega", "a_free"]
            + (["a_ind"] if asym else []) + ["beta"])


# ------------------------------------------------------------------------------------------ one asset
def _indicator_share(z: np.ndarray | None, settings: dict, positive: bool) -> tuple[float, float, float, float]:
    """E[z^2 I], E[z^2 (1-I)], E[z^4 I], E[z^4 (1-I)] under the stated law (I as set by the sign)."""
    law = settings["innovation"]
    if law == "resampled":
        ind = z > 0 if positive else z < 0
        omega = settings.get("row_weights")
        mean = np.mean if omega is None else (lambda v: float(np.sum(omega * v) / omega.sum()))
        return (float(mean(z**2 * ind)), float(mean(z**2 * ~ind)), float(mean(z**4 * ind)),
                float(mean(z**4 * ~ind)))
    if law == "normal":
        fourth = 3.0
    else:
        nu = settings["nu_value"]
        fourth = 3 * (nu - 2) / (nu - 4) if nu > 4 else math.inf
    return 0.5, 0.5, fourth / 2, fourth / 2


def fit_asset(r: np.ndarray, settings: dict, *, with_errors: bool, row_weights: np.ndarray | None = None) -> dict:
    """QML fit of one series. Raises FitRefused on any broken constraint or failed convergence. `row_weights`
    (one per row of r, or None for equal weights) weight each row's log-likelihood (S10)."""
    ar1 = settings["mean"] == "ar1"
    asym = settings["asymmetry"] != "off"
    sign = -1 if settings["asymmetry"] == "negative" else 1
    names = _names(settings)
    scale = float(np.std(r))
    if not scale > 0:
        raise FitRefused("input_shape", "A return series does not vary.", 0.0, "> 0")
    x = r / scale
    start = [float(x.mean())] + ([0.0] if ar1 else []) + [0.05, 0.05] + ([0.05] if asym else []) + [0.90]
    bounds = ([(None, None)] + ([(-0.9999, 0.9999)] if ar1 else []) + [(1e-8, None), (0.0, 1.5)]
              + ([(0.0, 1.5)] if asym else []) + [(0.0, 1.5)])
    n_rows = x.size - (1 if ar1 else 0)
    omega = None if row_weights is None else row_weights[x.size - n_rows:]

    def objective(theta):
        ll, scores, _, _, ok = garch_loglik(x, theta, ar1, asym, sign)
        if not ok:
            return 1e10, np.zeros_like(theta)
        if omega is None:
            value, grad = -ll.sum() / n_rows, -scores.sum(axis=0) / n_rows
        else:
            value, grad = -(omega * ll).sum() / omega.sum(), -(omega[:, None] * scores).sum(axis=0) / omega.sum()
        if not np.isfinite(value):  # The variance overflowed at this trial point: back off, as for `not ok`.
            return 1e10, np.zeros_like(theta)
        return value, grad

    result = checked_minimize(objective, np.array(start), jac=True, bounds=bounds, what="GARCH")
    theta = result.x
    hit = at_bounds(theta, bounds, names)
    if hit:
        raise FitRefused("constraint", "The likelihood's maximum lies on a constraint's edge, so the unconstrained "
                         "fit breaks it (alpha, beta >= 0, omega > 0, alpha + gamma >= 0 for positive variance, "
                         "|phi| < 1).", {"on_bound": hit, "values": dict(zip(names, map(float, theta)))},
                         "an interior maximum")
    ll, scores, e, h, ok = garch_loglik(x, theta, ar1, asym, sign)
    k = 2 if ar1 else 1
    values = dict(zip(names, map(float, theta)))
    a_free, a_ind = values["a_free"], values.get("a_ind", values["a_free"])
    beta = values["beta"]
    z = e / np.sqrt(h)
    fit = {"c": values["c"] * scale, "phi": values.get("phi", 0.0), "omega": values["omega"] * scale**2,
           "alpha": a_free, "gamma": a_ind - a_free, "a_free": a_free, "a_ind": a_ind, "beta": beta,
           "loglik": (float(ll.sum() - n_rows * math.log(scale)) if omega is None
                      else float((omega * ll).sum() - omega.sum() * math.log(scale))),
           "z": z, "sign": sign, "row_weights": omega,
           "h_next": float(values["omega"] + (a_ind if ((e[-1] > 0) if sign > 0 else (e[-1] < 0)) else a_free)
                           * e[-1] ** 2 + beta * h[-1]) * scale**2,
           "r_last": float(r[-1]), "optimizer_iterations": int(result.nit)}
    # Innovation law for the shocks.
    if settings["innovation"] == "student_t":
        if settings["nu_rule"] == "fixed":
            fit["nu"], fit["nu_profile"] = float(settings["nu"]), None
        else:
            if omega is None:
                profile = fit_nu_profile(lambda nu: float(np.sum(std_t_logpdf(z, nu))), what="innovation t")
            else:
                profile = fit_nu_profile(lambda nu: float(np.sum(omega * std_t_logpdf(z, nu))), what="innovation t")
            fit["nu"], fit["nu_profile"] = profile["nu_hat"], profile
    law = dict(settings, nu_value=fit.get("nu"), row_weights=omega)
    e2i, e2f, e4i, e4f = _indicator_share(z, law, positive=sign > 0)
    persistence = a_free * e2f + a_ind * e2i + beta
    fit["persistence"] = float(persistence)
    if persistence >= 1:
        raise FitRefused("constraint", "Persistence >= 1, so there is no long-run variance (Bollerslev Theorem 1).",
                         {"persistence": float(persistence), "alpha": a_free, "gamma": a_ind - a_free, "beta": beta},
                         "persistence < 1")
    if abs(fit["phi"]) >= 1:
        raise FitRefused("constraint", "|phi| >= 1: the mean is not stationary.", fit["phi"], "|phi| < 1")
    fit["unconditional_variance"] = fit["omega"] / (1 - persistence)
    fit["unconditional_mean"] = fit["c"] / (1 - fit["phi"])
    fourth = a_free**2 * e4f + a_ind**2 * e4i + 2 * beta * (a_free * e2f + a_ind * e2i) + beta**2
    fit["fourth_moment_value"] = float(fourth)
    fit["fourth_moment_finite"] = bool(fourth < 1)
    fit["bollerslev_theorem2"] = (float(3 * a_free**2 + 2 * a_free * beta + beta**2)
                                  if settings["asymmetry"] == "off" else None)
    if with_errors:
        ones = np.ones(n_rows) if omega is None else omega

        def total_gradient(theta_):
            return (ones[:, None] * garch_loglik(x, theta_, ar1, asym, sign)[1]).sum(axis=0)
        hessian = numeric_jacobian(total_gradient, theta, relative=1e-5)
        scores = ones[:, None] * scores  # Weighted scores: B = sum w^2 s s' (S10).
        errors = sandwich(hessian, scores)
        units = np.array([scale] + ([1.0] if ar1 else []) + [scale**2, 1.0] + ([1.0] if asym else []) + [1.0])
        se = None if errors["se"] is None else errors["se"] * units
        fit["se_robust"] = None if se is None else dict(zip(names, map(float, se)))
        fit["se_note"] = errors["note"]
        if settings["innovation"] == "student_t" and settings["nu_rule"] == "fit":
            fit["nu_se"] = _nu_errors(x, theta, ar1, asym, sign, fit["nu"], scores, hessian, ones)
    return fit


def _nu_errors(x, theta, ar1, asym, sign, nu, scores, hessian, ones) -> dict:
    """Two-step error of nu, which is fitted on the standardized residuals with the QML step held fixed: the
    same structure as Engle's (a, b), so eq. 33 (fitting.two_step_covariance). The nu score is the numerical
    derivative of the unit-variance t log density (Lange et al. sec. 3 differentiate numerically too)."""
    def z_of(t):
        _, _, e, h, ok = garch_loglik(x, t, ar1, asym, sign)
        return e / np.sqrt(h) if ok else np.full(x.size - (1 if ar1 else 0), np.nan)

    def s2(z, v):  # Per-row nu scores times the row weights (all 1 for an unweighted fit).
        return ones[:, None] * numeric_jacobian(lambda w: std_t_logpdf(z, w[0]), np.array([v]), relative=1e-5)

    z = z_of(theta)
    out = two_step_covariance(scores, hessian, s2(z, nu),
                              numeric_jacobian(lambda t: s2(z_of(t), nu).sum(axis=0), theta, relative=1e-5),
                              numeric_jacobian(lambda w: s2(z, w[0]).sum(axis=0), np.array([nu]), relative=1e-4))
    return {"se": None if out["se"] is None else float(out["se"][0]),
            "note": out["note"] + "; QML step (31) first, nu on its standardized residuals second"}


def fit_assets(values: np.ndarray, settings: dict, *, with_errors: bool,
               row_weights: np.ndarray | None = None) -> list[dict]:
    fits = []
    for i in range(values.shape[1]):
        try:
            fits.append(fit_asset(values[:, i], settings, with_errors=with_errors, row_weights=row_weights))
        except FitRefused as refusal:
            raise FitRefused(refusal.code, f"Asset {i}: {refusal.message}", refusal.found, refusal.expected) from None
    return fits


def stack(fits: list[dict], key: str) -> np.ndarray:
    return np.array([f[key] for f in fits], dtype=float)


def start_state(fits: list[dict], start: str) -> tuple[np.ndarray, np.ndarray]:
    """(h at the first simulated step, the return before it)."""
    if start == "unconditional":
        return stack(fits, "unconditional_variance"), stack(fits, "unconditional_mean")
    return stack(fits, "h_next"), stack(fits, "r_last")


def draw_shocks(fits: list[dict], settings: dict, rng: np.random.Generator, steps: int,
                residuals: np.ndarray | None, probabilities: np.ndarray | None = None) -> np.ndarray:
    law = settings["innovation"]
    assets = len(fits)
    if law == "normal":
        return rng.standard_normal((steps, assets))
    if law == "student_t":
        nu = stack(fits, "nu")
        return rng.standard_t(nu, (steps, assets)) * np.sqrt((nu - 2) / nu)
    return residuals[draw_rows(rng, residuals.shape[0], steps, probabilities)]


def simulate(fits: list[dict], settings: dict, rng: np.random.Generator, n_steps: int,
             residuals: np.ndarray | None) -> np.ndarray:
    burn = settings["burn_in"]
    probabilities = row_probabilities(fits[0].get("row_weights")) if residuals is not None else None
    z = draw_shocks(fits, settings, rng, burn + n_steps, residuals, probabilities)
    h0, r0 = start_state(fits, settings["start"])
    sign = fits[0]["sign"]
    out = garch_simulate(z, stack(fits, "c"), stack(fits, "phi"), stack(fits, "omega"), stack(fits, "a_free"),
                         stack(fits, "a_ind"), stack(fits, "beta"), sign, h0, r0)
    return out[burn:]


def residual_matrix(fits: list[dict]) -> np.ndarray:
    return np.column_stack([f["z"] for f in fits])


def card_parts(fits: list[dict], settings: dict) -> tuple[str, str]:
    """(discretization, known_bias) from the fits and settings."""
    persistence = stack(fits, "persistence")
    left = persistence ** settings["burn_in"]
    disc = (f"exact recursion on the grid (V1); started at the {settings['start'].replace('_', ' ')} state, "
            f"{settings['burn_in']} burn-in rows discarded; share of the start left after burn-in "
            f"(persistence^burn_in) up to {left.max():.3g}")
    bias = []
    if settings["innovation"] == "normal":
        bias.append("Normal innovations understate tails (V3).")
    bias.append("Fits are biased: alpha slightly up, beta down, so persistence slightly below the data's (V9).")
    finite = [f["fourth_moment_finite"] for f in fits]
    if all(finite):
        bias.append("Fourth moment finite for every asset (Bollerslev Theorem 2 condition, generalised to the law).")
    else:
        bias.append(f"Fourth moment infinite for {finite.count(False)} of {len(finite)} assets: kurtosis and other "
                    "fourth-moment statistics are unreliable on this output (V1).")
    if settings["asymmetry"] != "off":
        bias.append(f"Asymmetry indicator on {settings['asymmetry']} shocks"
                    + (" (as GJR eq. 9 published)." if settings["asymmetry"] == "positive" else "."))
    bias.append(uncertainty_text(settings).capitalize() + ".")
    return disc, " ".join(bias)


def asset_record(fit: dict) -> dict:
    keep = ("c", "phi", "omega", "alpha", "gamma", "beta", "persistence", "unconditional_variance", "loglik",
            "fourth_moment_finite", "fourth_moment_value", "bollerslev_theorem2", "se_robust", "se_note", "nu",
            "nu_profile", "nu_se", "optimizer_iterations")
    return {k: fit[k] for k in keep if k in fit}


# ------------------------------------------------------------------------------------------ the generator
class Garch:
    """Settings, all stated: `mean` ('constant' or 'ar1'), `asymmetry` ('off', 'positive' as GJR published,
    or 'negative'), `innovation` ('normal', 'student_t' or 'resampled'), `nu_rule` and `nu` (student_t
    only; otherwise None), `start` ('unconditional' or 'last_fitted'), `burn_in` (rows discarded) and
    `parameter_uncertainty`."""

    name = "garch"

    def __init__(self, *, mean: str, asymmetry: str, innovation: str, nu_rule, nu, start: str, burn_in: int,
                 parameter_uncertainty: str):
        self.settings = garch_settings(mean=mean, asymmetry=asymmetry, innovation=innovation, nu_rule=nu_rule, nu=nu,
                                       start=start, burn_in=burn_in, parameter_uncertainty=parameter_uncertainty)

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedGarch":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=30)
        w = check_weights(weights, data.values.shape[0])
        fits = fit_assets(data.values, self.settings, with_errors=True, row_weights=w)
        disc, bias = card_parts(fits, self.settings)
        card = make_card(self.name, self.settings, time_step=data.time_step, discretization=disc,
                         known_bias=bias + weights_text(w), learning_window=data.learning_window)
        record = {"method": "Gaussian QML per asset with robust SEs (Bollerslev-Wooldridge 1992)"
                            + ("" if w is None else "; weighted log-likelihood sum w_t l_t (S10)"),
                  "settings": self.settings, "assets": [asset_record(f) for f in fits],
                  "n_dates": data.values.shape[0], "weights": weights_record(w, data.values.shape[0])}
        return FittedGarch(params={"fits": fits, "residuals": residual_matrix(fits)}, n_fit_dates=data.values.shape[0],
                           weights=w, card=card, fit_record=record, n_assets=data.values.shape[1],
                           settings=self.settings)

    def direct(self, *, c, phi, omega, alpha, gamma, beta, time_step: str, nu_values=None) -> "FittedGarch":
        """A stated model, one value (or vector) per asset. innovation='resampled' needs data, so it is refused."""
        if self.settings["innovation"] == "resampled":
            raise FitRefused("bad_setting", "Resampled innovations need fitted residuals.", "resampled",
                             "normal or student_t")
        if self.settings["innovation"] == "student_t" and self.settings["nu_rule"] != "fixed":
            raise FitRefused("bad_setting", "A stated model needs nu_rule='fixed'.", self.settings["nu_rule"], "fixed")
        arrays = [np.atleast_1d(np.asarray(require(n, v), dtype=float))
                  for n, v in (("c", c), ("phi", phi), ("omega", omega), ("alpha", alpha), ("gamma", gamma),
                               ("beta", beta))]
        assets = max(a.size for a in arrays)
        c_, phi_, omega_, alpha_, gamma_, beta_ = (np.broadcast_to(a, (assets,)) for a in arrays)
        if self.settings["asymmetry"] == "off" and np.any(gamma_ != 0):
            raise FitRefused("bad_setting", "gamma must be 0 with asymmetry off.", gamma_.tolist(), 0)
        sign = -1 if self.settings["asymmetry"] == "negative" else 1
        fits = []
        for i in range(assets):
            a_free, a_ind = float(alpha_[i]), float(alpha_[i] + gamma_[i])
            if omega_[i] <= 0 or a_free < 0 or a_ind < 0 or beta_[i] < 0:
                raise FitRefused("constraint", f"Asset {i}: omega > 0, alpha >= 0, alpha + gamma >= 0 and beta >= 0 "
                                 "are needed for a positive variance.",
                                 {"omega": omega_[i], "alpha": a_free, "gamma": gamma_[i], "beta": beta_[i]}, "valid")
            fit = {"c": float(c_[i]), "phi": float(phi_[i]), "omega": float(omega_[i]), "alpha": a_free,
                   "gamma": float(gamma_[i]), "a_free": a_free, "a_ind": a_ind, "beta": float(beta_[i]), "sign": sign}
            if self.settings["innovation"] == "student_t":
                fit["nu"] = float(self.settings["nu"])
            law = dict(self.settings, nu_value=fit.get("nu"))
            e2i, e2f, e4i, e4f = _indicator_share(None, law, positive=sign > 0)
            fit["persistence"] = a_free * e2f + a_ind * e2i + fit["beta"]
            if fit["persistence"] >= 1 or abs(fit["phi"]) >= 1:
                raise FitRefused("constraint", f"Asset {i}: persistence and |phi| must be below 1.",
                                 {"persistence": fit["persistence"], "phi": fit["phi"]}, "< 1")
            fit["unconditional_variance"] = fit["omega"] / (1 - fit["persistence"])
            fit["unconditional_mean"] = fit["c"] / (1 - fit["phi"])
            fourth = a_free**2 * e4f + a_ind**2 * e4i + 2 * fit["beta"] * (a_free * e2f + a_ind * e2i) + fit["beta"]**2
            fit["fourth_moment_value"], fit["fourth_moment_finite"] = float(fourth), bool(fourth < 1)
            fit["bollerslev_theorem2"] = (float(3 * a_free**2 + 2 * a_free * fit["beta"] + fit["beta"]**2)
                                          if self.settings["asymmetry"] == "off" else None)
            fits.append(fit)
        if self.settings["start"] == "last_fitted":
            raise FitRefused("bad_setting", "A stated model has no last fitted state.", "last_fitted", "unconditional")
        disc, bias = card_parts(fits, self.settings)
        card = make_card(self.name, self.settings, time_step=require("time_step", time_step), discretization=disc,
                         known_bias=bias.replace("Fits are biased: alpha slightly up, beta down, so persistence "
                                                 "slightly below the data's (V9). ", ""), learning_window=None)
        record = {"method": "stated directly", "settings": self.settings, "assets": [asset_record(f) for f in fits]}
        return FittedGarch(params={"fits": fits, "residuals": None}, n_fit_dates=None, card=card, fit_record=record,
                           n_assets=assets, settings=self.settings)


class FittedGarch(ModelFitted):
    name = Garch.name

    def _simulate(self, params, rng, n_steps):
        return simulate(params["fits"], self.settings, rng, n_steps, params["residuals"])

    def _refit(self, values):
        fits = fit_assets(values, self.settings, with_errors=False, row_weights=self.weights)
        return {"fits": fits, "residuals": residual_matrix(fits)}

    def with_burn_in_check(self, *, master_seed: int, n_paths: int, n_steps: int) -> "FittedGarch":
        return burn_in_check(self, master_seed=master_seed, n_paths=n_paths, n_steps=n_steps)


# ------------------------------------------------------------------------------------------ burn-in check (V8)
def _path_statistics(path: np.ndarray) -> np.ndarray:
    """Mean squared return, and the maximum drawdown of the equal-weight log-price path."""
    book = path.mean(axis=1)
    level = np.concatenate([[0.0], np.cumsum(book)])
    drawdown = float(np.max(np.maximum.accumulate(level) - level))
    return np.array([float(np.mean(path**2)), drawdown])


def burn_in_check(fitted: ModelFitted, *, master_seed: int, n_paths: int, n_steps: int):
    """SPEC 5.3 item 5: rerun with the burn-in doubled and compare path statistics with their Monte Carlo
    error. Both runs use the same streams, path by path. A change beyond 2.576 paired SEs (99%) flags the
    stated burn-in as too short. Returns a copy whose card and fit record carry the result (acceptance 9c)."""
    from mc_standard import stream
    import copy
    stated = fitted.settings["burn_in"]
    doubled = copy.copy(fitted)
    doubled.settings = dict(fitted.settings, burn_in=max(2 * stated, 1))
    differences = []
    for k in range(require_int("n_paths", n_paths, minimum=2)):
        a = _path_statistics(fitted.sample(stream(master_seed, "burn_in/stated", k), n_steps=n_steps))
        b = _path_statistics(doubled.sample(stream(master_seed, "burn_in/stated", k), n_steps=n_steps))
        differences.append(b - a)
    differences = np.array(differences)
    rows = {}
    flagged = False
    for j, name in enumerate(("mean_squared_return", "max_drawdown")):
        estimate = mean_error(differences[:, j], sampling="plain", confidence=0.99)
        beyond = bool(estimate.lower > 0 or estimate.upper < 0)
        flagged = flagged or beyond
        rows[name] = {**estimate.to_dict(), "beyond_mc_error": beyond}
    result = {"stated_burn_in": stated, "doubled_burn_in": max(2 * stated, 1), "n_paths": n_paths,
              "n_steps": n_steps, "master_seed": master_seed, "change_when_doubled": rows, "flagged": flagged}
    text = (f" Burn-in doubling check ({n_paths} paths of {n_steps} rows): "
            + ("the path statistics changed beyond Monte Carlo error, so the stated burn-in is too short."
               if flagged else "no change beyond Monte Carlo error at 99%."))
    out = copy.copy(fitted)
    out.fit_record = dict(fitted.fit_record, burn_in_check=result)
    out.card = type(fitted.card)(**{**fitted.card.to_dict(), "known_bias": fitted.card.known_bias + text,
                                    "learning_window": fitted.card.learning_window})
    return out
