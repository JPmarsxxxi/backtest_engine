"""Dynamic conditional correlation, DCC(1,1), fitted in two steps (SPEC 5.1 `dcc`; Engle 2002).

Step 1: each asset's GARCH from `garch` (same settings), giving standardized residuals eps.
Step 2: Q_t = (1 - a - b) S + a eps_{t-1} eps_{t-1}' + b Q_{t-1}, R_t = diag(Q_t)^-1/2 Q_t diag(Q_t)^-1/2,
with S the sample correlation of eps (eq. 23), (a, b) maximising eq. 29 with step 1 held fixed (eq. 32).
Standard errors of (a, b) use the two-step correction, eq. 33 (Newey-McFadden Theorem 6.1); step 1's are
robust per asset. S is held at its estimate in eq. 33, so its own estimation error is not included.

Refused: one asset; S not positive definite (too few dates); a or b on a bound; a + b >= 1.

Innovations (stated): `normal`; `student_t` (a multivariate t with one nu, scaled to unit variance, nu
fitted by profile likelihood on the de-correlated residuals or stated); `resampled` (whole dates of the
de-correlated residuals u_t = L_t^-1 eps_t, L_t the Cholesky factor of R_t, redrawn and re-correlated by
the simulated L_t). The last two are INFERENCE: Engle states only the normal and t(4) variants.

Weighted (S10): both steps maximise weighted log-likelihoods sum w_t l_t (step 1 through `garch`, step 2
eq. 29 weighted); S is the weighted correlation of eps; eq. 33's scores and Hessians are the weighted ones;
resampled de-correlated shocks are drawn with probability proportional to the row's weight.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

from .base import (FitRefused, ModelFitted, check_weights, draw_rows, make_card, prepare, row_probabilities,
                   weights_record, weights_text)
from .fitting import (at_bounds, checked_minimize, dcc_loglik, dcc_simulate, factor_covariance, fit_nu_profile,
                      garch_loglik, numeric_jacobian, two_step_covariance)
from . import garch as G


def _q_path(eps: np.ndarray, s: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Q_t for t = 0..n (the last one is Q for the step after the data), and the de-correlated residuals."""
    n, k = eps.shape
    q = s.copy()
    u = np.empty_like(eps)
    for t in range(n):
        if t > 0:
            q = (1 - a - b) * s + a * np.outer(eps[t - 1], eps[t - 1]) + b * q
        d = 1 / np.sqrt(np.diag(q))
        u[t] = np.linalg.solve(np.linalg.cholesky(q * np.outer(d, d)), eps[t])
    q_next = (1 - a - b) * s + a * np.outer(eps[-1], eps[-1]) + b * q
    return q_next, u


def _mvt_std_logpdf(u: np.ndarray, nu: float) -> np.ndarray:
    k = u.shape[1]
    return (special.gammaln((nu + k) / 2) - special.gammaln(nu / 2) - k / 2 * math.log(math.pi * (nu - 2))
            - (nu + k) / 2 * np.log1p(np.sum(u**2, axis=1) / (nu - 2)))


def _second_step(eps: np.ndarray, s: np.ndarray, omega: np.ndarray | None = None) -> dict:
    """Maximize eq. 29 over (a, b). Searched as p = a + b in [0, 1] and w = a / p in [0, 1], so every edge of
    the model (a = 0, b = 0, a + b = 1) is a box bound and a maximum on one is refused with its values (SPEC
    section 6); at p = 1 eq. 23 is still computable, so the optimizer is not stopped by an invisible wall."""
    n = eps.shape[0]
    bounds = [(0.0, 1.0), (0.0, 1.0)]

    def ab(x):
        return x[0] * x[1], x[0] * (1 - x[1])

    def value(x):
        ll, ok = dcc_loglik(eps, s, *ab(x))
        if not ok:
            return None
        value_ = -ll.sum() / n if omega is None else -(omega * ll).sum() / omega.sum()
        return value_ if np.isfinite(value_) else None  # An overflowed trial point backs off (user, 2026-11-15).

    def objective(x):
        # Central-difference gradient taken here, so a trial point where R_t is singular (for example a = 1,
        # b = 0) returns a large value with a zero gradient and the line search backs off, as in garch.
        f = value(x)
        if f is None:
            return 1e10, np.zeros(2)
        grad = np.zeros(2)
        for j in range(2):
            h = 1e-7
            up, down = x.copy(), x.copy()
            up[j], down[j] = min(x[j] + h, 1.0), max(x[j] - h, 0.0)
            fu, fd = value(up), value(down)
            if fu is None or fd is None:
                return 1e10, np.zeros(2)
            grad[j] = (fu - fd) / (up[j] - down[j])
        return f, grad

    result = checked_minimize(objective, np.array([0.95, 0.05 / 0.95]), jac=True, bounds=bounds,
                              what="DCC correlation")
    a, b = map(float, ab(result.x))
    hit = at_bounds(result.x, bounds, ["a + b", "a / (a + b)"])
    if hit:
        named = [h.replace("a + b at its upper limit 1", "a + b = 1 (not mean reverting, Engle 2002 sec. 3)")
                  .replace("a + b at its lower limit 0", "a = b = 0")
                  .replace("a / (a + b) at its lower limit 0", "a = 0")
                  .replace("a / (a + b) at its upper limit 1", "b = 0") for h in hit]
        raise FitRefused("constraint", "The correlation likelihood's maximum lies on a constraint's edge "
                         "(a, b >= 0, a + b < 1).", {"on_bound": named, "a": a, "b": b, "a_plus_b": a + b},
                         "an interior maximum")
    if a + b >= 1:
        raise FitRefused("constraint", "a + b >= 1: correlation is not mean reverting (Engle 2002 sec. 3).",
                         {"a": a, "b": b, "a_plus_b": a + b}, "a + b < 1")
    ll = dcc_loglik(eps, s, a, b)[0]
    return {"a": a, "b": b, "loglik": float(ll.sum() if omega is None else (omega * ll).sum()), "iterations": int(result.nit)}


def _first_step_pieces(values: np.ndarray, fits: list[dict], settings: dict):
    """Per-asset (scaled) parameter vectors and a function giving eps and scores at given parameters."""
    ar1 = settings["mean"] == "ar1"
    asym = settings["asymmetry"] != "off"
    sign = -1 if settings["asymmetry"] == "negative" else 1
    thetas, scales = [], []
    for i, f in enumerate(fits):
        scale = float(np.std(values[:, i]))
        theta = ([f["c"] / scale] + ([f["phi"]] if ar1 else []) + [f["omega"] / scale**2, f["a_free"]]
                 + ([f["a_ind"]] if asym else []) + [f["beta"]])
        thetas.append(np.array(theta))
        scales.append(scale)

    def evaluate(i, theta):
        ll, scores, e, h, ok = garch_loglik(values[:, i] / scales[i], theta, ar1, asym, sign)
        return e / np.sqrt(h), scores, ok

    return thetas, evaluate


def two_step_errors(values: np.ndarray, fits: list[dict], settings: dict, eps: np.ndarray, s: np.ndarray,
                    a: float, b: float, omega: np.ndarray | None = None) -> dict:
    """Engle (2002) eq. 33 for (a, b), by numerical derivatives. A's are sums of Hessians, B's sums of
    score outer products; the first step is block-diagonal across assets. With row weights every score is
    the weighted one and every Hessian that of the weighted sum (S10)."""
    phi = np.array([a, b])
    ones = np.ones(eps.shape[0]) if omega is None else omega
    thetas, evaluate = _first_step_pieces(values, fits, settings)

    class _Step(Exception):
        pass

    def l2_vector(eps_, phi_):
        ll, ok = dcc_loglik(eps_, s, phi_[0], phi_[1])
        if not ok:
            raise _Step(phi_.tolist())
        return ones * ll

    def weighted(i, t):
        z, scores, ok = evaluate(i, t)
        return z, ones[:, None] * scores, ok

    try:
        return _two_step(values, eps, phi, thetas, weighted, l2_vector)
    except _Step as step:
        # The fit stands; only its errors are unavailable (as in regime_switch). Near a + b = 1 a derivative
        # step can leave the region where R_t is positive definite.
        return {"se": None, "note": f"no two-step errors: a numerical-derivative step at (a, b) = {step.args[0]} "
                                    "left the region where R_t is positive definite (a + b is close to 1)"}


def _two_step(values, eps, phi, thetas, evaluate, l2_vector) -> dict:

    def g2(eps_):
        return numeric_jacobian(lambda p: l2_vector(eps_, p).sum(), phi, relative=1e-4)

    s2 = numeric_jacobian(lambda p: l2_vector(eps, p), phi, relative=1e-4)          # (n, 2)
    a22 = numeric_jacobian(lambda p: numeric_jacobian(lambda q: l2_vector(eps, q).sum(), p, relative=1e-4),
                           phi, relative=1e-4)
    blocks_s1, blocks_a11, blocks_a21 = [], [], []
    for i, theta in enumerate(thetas):
        _, scores, _ = evaluate(i, theta)
        blocks_s1.append(scores)
        blocks_a11.append(numeric_jacobian(lambda t: evaluate(i, t)[1].sum(axis=0), theta, relative=1e-5))

        def g2_of_theta(t, i=i):
            moved = eps.copy()
            moved[:, i] = evaluate(i, t)[0]
            return g2(moved)
        blocks_a21.append(numeric_jacobian(g2_of_theta, theta, relative=1e-5))   # (2, p_i)
    psi = s2.copy()
    for scores, a11, a21 in zip(blocks_s1, blocks_a11, blocks_a21):
        try:
            psi -= scores @ np.linalg.solve(a11, a21.T)  # s1_t A11^-1 A21' (A11 symmetric)
        except np.linalg.LinAlgError:
            return {"se": None, "note": "a first-step Hessian is singular; no two-step errors"}
    try:
        inv22 = np.linalg.inv((a22 + a22.T) / 2)
    except np.linalg.LinAlgError:
        return {"se": None, "note": "second-step Hessian singular; no two-step errors"}
    cov = inv22 @ (psi.T @ psi) @ inv22
    return {"se": {"a": float(np.sqrt(max(cov[0, 0], 0))), "b": float(np.sqrt(max(cov[1, 1], 0)))},
            "covariance": cov.tolist(), "note": "two-step corrected (Engle 2002 eq. 33); S held at its estimate"}


def weighted_correlation(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
    mean = omega @ x / omega.sum()
    centred = x - mean
    cov = (centred * omega[:, None]).T @ centred
    d = 1 / np.sqrt(np.diag(cov))
    return cov * np.outer(d, d)


def _estimate(values: np.ndarray, settings: dict, *, with_errors: bool, row_weights: np.ndarray | None = None) -> dict:
    n, k = values.shape
    if k < 2:
        raise FitRefused("too_few_assets", "DCC models correlation, so it needs at least two assets.", k, ">= 2")
    fits = G.fit_assets(values, settings, with_errors=with_errors, row_weights=row_weights)
    eps = G.residual_matrix(fits)
    omega = fits[0]["row_weights"]  # Weights of the residual rows (the first row dropped under an AR(1) mean).
    # Equal weights: the weighted correlation is the sample correlation, computed the plain way.
    s = np.corrcoef(eps, rowvar=False) if row_probabilities(omega) is None else weighted_correlation(eps, omega)
    factor_covariance(s, singular_route="refuse", what="unconditional correlation S of the standardized residuals")
    step2 = _second_step(eps, s, omega)
    q_next, u = _q_path(eps, s, step2["a"], step2["b"])
    params = {"fits": fits, "s": s, "a": step2["a"], "b": step2["b"], "q_next": q_next, "u": u, "eps": eps,
              "loglik_correlation": step2["loglik"], "u_probabilities": row_probabilities(omega)}
    if settings["innovation"] == "student_t":
        if settings["nu_rule"] == "fixed":
            params["nu"], params["nu_profile"] = float(settings["nu"]), None
        elif omega is None:
            profile = fit_nu_profile(lambda nu: float(np.sum(_mvt_std_logpdf(u, nu))), what="DCC innovation t")
            params["nu"], params["nu_profile"] = profile["nu_hat"], profile
        else:
            profile = fit_nu_profile(lambda nu: float(np.sum(omega * _mvt_std_logpdf(u, nu))), what="DCC innovation t")
            params["nu"], params["nu_profile"] = profile["nu_hat"], profile
    if with_errors:
        params["errors"] = two_step_errors(values, fits, settings, eps, s, step2["a"], step2["b"], omega)
        if settings["innovation"] == "student_t" and settings["nu_rule"] == "fit":
            params["nu_se"] = _nu_errors(values, fits, settings, s, step2["a"], step2["b"], params["nu"], omega)
    return params


def _nu_errors(values, fits, settings, s, a, b, nu, omega=None) -> dict:
    """Error of nu, fitted on the de-correlated residuals u with every earlier step held fixed. Eq. 33's
    structure with the earlier steps stacked as one first step (theta_1..theta_k, a, b), whose moments are the
    per-asset GARCH scores and the per-row (a, b) scores of eq. 29. INFERENCE: Engle states eq. 33 for two
    steps; stacking the first two as one GMM step is how Newey-McFadden's two-step result covers a third.
    S is held at its estimate, as in eq. 33 here."""
    thetas, evaluate = _first_step_pieces(values, fits, settings)
    sizes = [t.size for t in thetas]
    full = np.concatenate(thetas + [np.array([a, b])])
    rows = G.residual_matrix(fits).shape[0]
    ones = np.ones(rows) if omega is None else omega

    def split(p):
        cuts = np.cumsum(sizes)
        return np.split(p[:cuts[-1]], cuts[:-1]), p[cuts[-1]:]

    def eps_of(p):
        parts, _ = split(p)
        out = []
        for i, t in enumerate(parts):
            z, _, ok = evaluate(i, t)
            out.append(z if ok else np.full(rows, np.nan))
        return np.column_stack(out)

    def first_moments(p):
        parts, phi = split(p)
        e = eps_of(p)
        if not np.all(np.isfinite(e)):
            return np.full((rows, full.size), np.nan)

        def l2(q):
            ll, ok = dcc_loglik(e, s, q[0], q[1])
            return ll if ok else np.full(rows, np.nan)
        garch_scores = [evaluate(i, t)[1] for i, t in enumerate(parts)]
        return ones[:, None] * np.column_stack(garch_scores + [numeric_jacobian(l2, phi, relative=1e-4)])

    def u_of(p):
        e = eps_of(p)
        _, phi = split(p)
        if not np.all(np.isfinite(e)):
            return np.full_like(e, np.nan)
        try:
            return _q_path(e, s, phi[0], phi[1])[1]
        except np.linalg.LinAlgError:
            return np.full_like(e, np.nan)

    def s2(u, v):
        return ones[:, None] * numeric_jacobian(lambda w: _mvt_std_logpdf(u, w[0]), np.array([v]), relative=1e-5)

    u = u_of(full)
    out = two_step_covariance(first_moments(full),
                              numeric_jacobian(lambda p: first_moments(p).sum(axis=0), full, relative=1e-5),
                              s2(u, nu), numeric_jacobian(lambda p: s2(u_of(p), nu).sum(axis=0), full, relative=1e-5),
                              numeric_jacobian(lambda w: s2(u, w[0]).sum(axis=0), np.array([nu]), relative=1e-4))
    return {"se": None if out["se"] is None else float(out["se"][0]),
            "note": out["note"] + "; per-asset GARCH and (a, b) stacked as the first step, nu second; S held"}


def _draw_u(params: dict, settings: dict, rng: np.random.Generator, steps: int) -> np.ndarray:
    k = params["s"].shape[0]
    law = settings["innovation"]
    if law == "normal":
        return rng.standard_normal((steps, k))
    if law == "student_t":
        nu = params["nu"]
        return rng.standard_normal((steps, k)) * np.sqrt((nu - 2) / rng.chisquare(nu, steps))[:, None]
    return params["u"][draw_rows(rng, params["u"].shape[0], steps, params.get("u_probabilities"))]


def simulate(params: dict, settings: dict, rng: np.random.Generator, n_steps: int) -> np.ndarray:
    burn = settings["burn_in"]
    u = _draw_u(params, settings, rng, burn + n_steps)
    q_start = params["s"] if settings["start"] == "unconditional" else params["q_next"]
    eps, _ = dcc_simulate(u, params["s"], params["a"], params["b"], q_start)
    fits = params["fits"]
    h0, r0 = G.start_state(fits, settings["start"])
    out = G.garch_simulate(eps, G.stack(fits, "c"), G.stack(fits, "phi"), G.stack(fits, "omega"),
                           G.stack(fits, "a_free"), G.stack(fits, "a_ind"), G.stack(fits, "beta"), fits[0]["sign"],
                           h0, r0)
    return out[burn:]


class Dcc:
    """Settings as `garch` (they govern step 1, the start and the burn-in), with the innovation law applied
    to the de-correlated shocks: `mean`, `asymmetry`, `innovation`, `nu_rule`, `nu`, `start`, `burn_in`,
    `parameter_uncertainty`."""

    name = "dcc"

    def __init__(self, *, mean: str, asymmetry: str, innovation: str, nu_rule, nu, start: str, burn_in: int,
                 parameter_uncertainty: str):
        self.settings = G.garch_settings(mean=mean, asymmetry=asymmetry, innovation=innovation, nu_rule=nu_rule,
                                         nu=nu, start=start, burn_in=burn_in,
                                         parameter_uncertainty=parameter_uncertainty)

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedDcc":
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=30)
        w = check_weights(weights, data.values.shape[0])
        params = _estimate(data.values, self.settings, with_errors=True, row_weights=w)
        disc, bias = G.card_parts(params["fits"], self.settings)
        disc += (f"; correlation by DCC(1,1) from {'S' if self.settings['start'] == 'unconditional' else 'the last Q'}"
                 f" (a = {params['a']:.3g}, b = {params['b']:.3g})")
        bias += (" Real data are more complicated than DCC: structural breaks in correlation are missed (Engle 2002, "
                 "7.3-7.4); tail dependence beyond the innovation law is not modelled." + weights_text(w))
        card = make_card(self.name, self.settings, time_step=data.time_step, discretization=disc, known_bias=bias,
                         learning_window=data.learning_window)
        record = {"method": "two-step DCC (Engle 2002 eqs. 31-32): per-asset Gaussian QML GARCH, then (a, b)",
                  "settings": self.settings, "a": params["a"], "b": params["b"],
                  "two_step_errors": params["errors"], "loglik_correlation": params["loglik_correlation"],
                  "S": params["s"].tolist(), "nu": params.get("nu"), "nu_profile": params.get("nu_profile"),
                  "nu_se": params.get("nu_se"),
                  "assets": [G.asset_record(f) for f in params["fits"]], "n_dates": data.values.shape[0],
                  "weights": weights_record(w, data.values.shape[0])}
        return FittedDcc(params=params, n_fit_dates=data.values.shape[0], weights=w, card=card, fit_record=record,
                         n_assets=data.values.shape[1], settings=self.settings)


class FittedDcc(ModelFitted):
    name = Dcc.name

    def _simulate(self, params, rng, n_steps):
        return simulate(params, self.settings, rng, n_steps)

    def _refit(self, values):
        return _estimate(values, self.settings, with_errors=False, row_weights=self.weights)

    def with_burn_in_check(self, *, master_seed: int, n_paths: int, n_steps: int) -> "FittedDcc":
        return G.burn_in_check(self, master_seed=master_seed, n_paths=n_paths, n_steps=n_steps)

    def correlation_path(self, rng: np.random.Generator, n_steps: int) -> np.ndarray:
        """The simulated (0,1) correlation for one path, for the keeps-and-breaks checks."""
        u = _draw_u(self.params, self.settings, rng, n_steps)
        q_start = self.params["s"] if self.settings["start"] == "unconditional" else self.params["q_next"]
        return dcc_simulate(u, self.params["s"], self.params["a"], self.params["b"], q_start)[1]

