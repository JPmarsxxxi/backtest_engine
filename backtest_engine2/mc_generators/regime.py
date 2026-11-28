"""K-state Markov-switching returns (SPEC 5.1a `regime_switch`), wrapping the user's `regime-switch` repo.

Fitting: maximum likelihood by Baum-Welch, `regime_switch.hmm.fit` (scaled forward filter, EM; checked
against hmmlearn in the repo's tests), imported read-only. That code seeds its k-means++ starts from an
integer, so the seed is a stated setting (`start_seed`); with `refit_per_path` each refit's seed is drawn
from the path's own stream (S2). Only normal states can be fitted: the repo has no t-state Baum-Welch,
so `state_law='student_t'` is for stated models only (simulated as `sim.markov_switching_t` does: a
standardized t scaled by the state's sd).

Simulating: the chain starts from its stationary distribution (Hamilton 1989 sec. 4.1) or, as a stated
alternative, from the filtered probabilities at the last fitted date; then r_t = mu_{s_t} + sd_{s_t} z_t.
Exact on the grid. Sojourns are geometric (S5) and the autocorrelation of |r| decays exponentially (S6).

Weighted (S10): the weighted per-step predictive log-likelihood sum w_t l_t (Nystrup et al. 2018 eq. 3,
l_t from `_per_step_loglik`) is maximised numerically, started from the repo's (unweighted) Baum-Welch fit.
Parameters are searched as mu, log variance and, per row of G, log(G_ij / G_ii), so every value stays
admissible; the initial distribution delta is held at the Baum-Welch fit. A weighted maximum with a
transition probability on its edge or a collapsed variance is refused, as for the unweighted fit. Equal
weights make the weighted likelihood a constant multiple of the plain one, whose maximiser Baum-Welch
already found (its convergence is checked), so they return the Baum-Welch fit.

States with a staying probability of at most 0.5 are flagged as non-persistent "spike" states on the
card, using the repo's own persistence rule (`hmm.fit(persistent=True)` keeps fits with P(stay) > 0.5);
they are never relabelled (S2, S6).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import (UNCERTAINTY, FitRefused, ModelFitted, check_weights, make_card, prepare, require, require_int,
                   require_positive, uncertainty_text, weights_record, weights_text)
from .fitting import at_bounds, checked_minimize, numeric_jacobian, regime_step_loglik, sandwich

REGIME_REPO = Path(os.environ.get("MC_REGIME_REPO", r"C:\Users\User\regime-switch"))
CACHE = Path(__file__).resolve().parent / ".numba_cache"
STATE_LAWS = ("normal", "student_t")
START_RULES = ("kmeans", "persistent")
INITIAL = ("stationary", "last_filtered")
_HMM = None


def repo_module(name: str):
    """Import `regime_switch.<name>` read-only: no bytecode and no numba cache are written into the repo.
    Every import of the repo goes through here."""
    import importlib
    import numba
    CACHE.mkdir(exist_ok=True)
    numba.config.CACHE_DIR = str(CACHE)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    added = str(REGIME_REPO)
    sys.path.insert(0, added)
    try:
        return importlib.import_module(f"regime_switch.{name}")
    finally:
        sys.path.remove(added)
        sys.dont_write_bytecode = before


def _hmm():
    global _HMM
    if _HMM is None:
        _HMM = repo_module("hmm")
    return _HMM


def stationary(g: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(g.T)
    v = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    return v / v.sum()


def _per_step_loglik(x: np.ndarray, mu, var, g, delta) -> tuple[np.ndarray, np.ndarray]:
    """Log predictive density per step from the scaled forward filter, and the filtered probabilities."""
    hmm = _hmm()
    p, m = hmm._dens(x, np.asarray(mu, float), np.asarray(var, float))
    a = np.empty_like(p)
    out = np.empty(x.size)
    u = delta * p[0]
    for t in range(x.size):
        if t > 0:
            u = (a[t - 1] @ g) * p[t]
        c = u.sum()
        a[t] = u / c
        out[t] = np.log(c) + m[t]
    return out, a


def _unpack(theta: np.ndarray, k: int):
    mu, var = theta[:k], theta[k:2 * k]
    off = theta[2 * k:].reshape(k, k - 1)
    g = np.empty((k, k))
    for i in range(k):
        g[i, [j for j in range(k) if j != i]] = off[i]
        g[i, i] = 1 - off[i].sum()
    return mu, var, g


def _pack(mu, var, g) -> np.ndarray:
    k = len(mu)
    off = [g[i, j] for i in range(k) for j in range(k) if j != i]
    return np.concatenate([mu, var, off])


def _robust_errors(x, mu, var, g, delta, omega=None) -> dict:
    k = len(mu)
    theta = _pack(mu, var, g)
    ones = np.ones(x.size) if omega is None else omega

    def contributions(t):
        m_, v_, g_ = _unpack(t, k)
        if np.any(v_ <= 0) or np.any(g_ < 0):
            return np.full(x.size, np.nan)
        return ones * _per_step_loglik(x, m_, v_, g_, delta)[0]

    scores = numeric_jacobian(contributions, theta, relative=1e-5)
    hessian = numeric_jacobian(lambda t: numeric_jacobian(lambda s: contributions(s).sum(), t, relative=1e-5),
                               theta, relative=1e-4)
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(hessian)):
        return {"se": None, "note": "no standard errors: the per-step likelihood is not finite at a parameter step "
                                    "used for the numerical derivatives (a probability step left [0, 1], or the "
                                    "forward filter's predictive density underflowed to 0)"}
    out = sandwich(hessian, scores)
    names = ([f"mu_{i}" for i in range(k)] + [f"var_{i}" for i in range(k)]
             + [f"G_{i}{j}" for i in range(k) for j in range(k) if j != i])
    return {"se": None if out["se"] is None else dict(zip(names, map(float, out["se"]))),
            "note": out["note"] + "; scores of the per-step predictive log density; delta held at its fit"
                    + ("" if omega is None else "; weighted scores and Hessian (S10)")}


def _to_search(mu, var, g) -> np.ndarray:
    k = len(mu)
    logits = [np.log(g[i, j] / g[i, i]) for i in range(k) for j in range(k) if j != i]
    return np.concatenate([mu, np.log(var), logits])


def _from_search(z: np.ndarray, k: int):
    mu, var = z[:k], np.exp(z[k:2 * k])
    logits = z[2 * k:].reshape(k, k - 1)
    g = np.empty((k, k))
    for i in range(k):
        row = np.concatenate([[0.0], logits[i]])
        row = np.exp(row - row.max())
        row /= row.sum()
        others = [j for j in range(k) if j != i]
        g[i, i] = row[0]
        g[i, others] = row[1:]
    return mu, var, g


def _weighted_estimate(x: np.ndarray, settings: dict, seed: int, omega: np.ndarray, *, with_errors: bool) -> dict:
    """Maximise sum w_t l_t numerically from the Baum-Welch fit (module docstring)."""
    start = _estimate(x, settings, seed, with_errors=False)
    if np.all(omega == omega[0]):
        params = dict(start, weighted_search="equal weights: the Baum-Welch maximiser is the weighted one")
        if with_errors:
            params["errors"] = _robust_errors(x, start["mu"], start["var"], start["G"], start["delta"], omega)
        return params
    k = settings["n_states"]
    delta = start["delta"]
    total = float(omega.sum())

    def value(z):
        mu, var, g = _from_search(z, k)
        ll, _ = regime_step_loglik(x, mu, var, g, delta)
        out = -float((omega * ll).sum()) / total
        return out if np.isfinite(out) else None

    def objective(z):
        f = value(z)
        if f is None:
            return 1e10, np.zeros_like(z)
        grad = np.empty_like(z)
        for j in range(z.size):
            h = 1e-6 * max(1.0, abs(z[j]))
            up, down = z.copy(), z.copy()
            up[j] += h
            down[j] -= h
            fu, fd = value(up), value(down)
            if fu is None or fd is None:
                return 1e10, np.zeros_like(z)
            grad[j] = (fu - fd) / (2 * h)
        return f, grad

    result = checked_minimize(objective, _to_search(start["mu"], start["var"], start["G"]), jac=True,
                              bounds=None, what="weighted regime", max_iter=settings["max_iter"])
    mu, var, g = _from_search(result.x, k)
    floor = 1e-12 * x.var()
    if np.any(var <= floor * (1 + 1e-6)):
        raise FitRefused("constraint", "A state's variance collapsed in the weighted fit: a degenerate state.",
                         var.tolist(), f"> {floor:g}")
    edges = at_bounds(g.ravel(), [(0.0, 1.0)] * g.size, [f"G_{i}{j}" for i in range(k) for j in range(k)])
    if edges:
        raise FitRefused("constraint", "A transition probability of the weighted fit lies on its edge, so the "
                         "transition matrix is not an interior maximum.", {"edges": edges, "G": g.tolist()},
                         "every transition probability strictly inside (0, 1)")
    ll, filtered = regime_step_loglik(x, mu, var, g, delta)
    params = {"mu": mu, "var": var, "G": g, "delta": delta, "loglik": float((omega * ll).sum()),
              "stationary": stationary(g), "filtered_last": filtered[-1], "nu": None,
              "weighted_search": f"L-BFGS-B from the Baum-Welch fit, {int(result.nit)} iterations",
              "baum_welch_start": {"mu": start["mu"].tolist(), "var": start["var"].tolist(),
                                   "G": start["G"].tolist(), "loglik_unweighted": start["loglik"]}}
    if with_errors:
        params["errors"] = _robust_errors(x, mu, var, g, delta, omega)
    return params


def _estimate(x: np.ndarray, settings: dict, seed: int, *, with_errors: bool) -> dict:
    hmm = _hmm()
    k = settings["n_states"]
    fit = hmm.fit(x, n_components=k, n_init=settings["n_starts"], max_iter=settings["max_iter"],
                  tol=settings["tolerance"], seed=int(seed), persistent=settings["start_rule"] == "persistent")
    mu, var, g, delta = (np.array(fit[key], dtype=float) for key in ("mu", "var", "G", "delta"))
    floor = 1e-12 * x.var()
    if np.any(var <= floor * (1 + 1e-6)):
        raise FitRefused("constraint", "A state's variance collapsed to the repo's floor: a degenerate state.",
                         var.tolist(), f"> {floor:g}")
    # A transition probability on its edge (0 or 1) is a maximum on a constraint's edge: refused, as in garch
    # (same rule and tolerance, `fitting.at_bounds`). A stay of 1 is an absorbing state the fit never left.
    edges = at_bounds(g.ravel(), [(0.0, 1.0)] * g.size, [f"G_{i}{j}" for i in range(k) for j in range(k)])
    if edges:
        raise FitRefused("constraint", "A transition probability lies on its edge (a state never left or never "
                         "entered in the fit), so the transition matrix is not an interior maximum.",
                         {"edges": edges, "G": g.tolist()}, "every transition probability strictly inside (0, 1)")
    # Convergence: one more EM sweep must not raise the likelihood by more than the stated tolerance.
    # The repo's _em returns the likelihood computed at the start of its last sweep, so the swept parameters
    # are scored here with the repo's own forward filter.
    swept = hmm._em(x, mu.copy(), var.copy(), g.copy(), delta.copy(), 1, settings["tolerance"], floor)
    ll_next = float(hmm.forward(x, *swept[:4])[1])
    if ll_next - fit["ll"] > max(settings["tolerance"], 1e-9 * abs(fit["ll"])):
        raise FitRefused("no_convergence", "Baum-Welch stopped at max_iter before the stated tolerance.",
                         {"loglik": float(fit["ll"]), "gain_on_next_sweep": float(ll_next - fit["ll"]),
                          "max_iter": settings["max_iter"]}, "a converged fit")
    _, filtered = _per_step_loglik(x, mu, var, g, delta)
    params = {"mu": mu, "var": var, "G": g, "delta": delta, "loglik": float(fit["ll"]),
              "stationary": stationary(g), "filtered_last": filtered[-1], "nu": None}
    if with_errors:
        params["errors"] = _robust_errors(x, mu, var, g, delta)
    return params


def _states_text(params: dict) -> tuple[str, list[int]]:
    stay = np.diag(params["G"])
    share = params["stationary"]
    spikes = [i for i, p in enumerate(stay) if p <= 0.5]
    sojourn = lambda p: "absorbing: never left" if p >= 1 else f"mean sojourn {1 / (1 - p):.3g} rows"
    parts = [f"state {i}: sd {np.sqrt(v):.3g}, stay {p:.3f} ({sojourn(p)}), share {s:.2f}"
             for i, (v, p, s) in enumerate(zip(params["var"], stay, share))]
    return "; ".join(parts), spikes


class RegimeSwitch:
    """Settings, all stated: `n_states`, `state_law` ('normal'; 'student_t' only for direct models), `nu`
    (student_t only), `n_starts`, `tolerance`, `max_iter`, `start_rule` ('kmeans' or 'persistent', the
    repo's two start schemes), `start_seed` (integer for the repo's k-means++ starts), `initial_state`
    ('stationary' or 'last_filtered') and `parameter_uncertainty`."""

    name = "regime_switch"

    def __init__(self, *, n_states: int, state_law: str, nu, n_starts: int, tolerance: float, max_iter: int,
                 start_rule: str, start_seed: int, initial_state: str, parameter_uncertainty: str):
        law = require("state_law", state_law, STATE_LAWS)
        if law == "student_t":
            nu = require_positive("nu", nu)
            if nu <= 2:
                raise FitRefused("constraint", "nu <= 2 has no variance.", nu, "nu > 2")
        elif nu is not None:
            raise FitRefused("bad_setting", "nu applies only to state_law='student_t'.", nu, None)
        self.settings = {"n_states": require_int("n_states", n_states, minimum=2), "state_law": law, "nu": nu,
                         "n_starts": require_int("n_starts", n_starts, minimum=1),
                         "tolerance": require_positive("tolerance", tolerance),
                         "max_iter": require_int("max_iter", max_iter, minimum=1),
                         "start_rule": require("start_rule", start_rule, START_RULES),
                         "start_seed": require_int("start_seed", start_seed, minimum=0),
                         "initial_state": require("initial_state", initial_state, INITIAL),
                         "parameter_uncertainty": require("parameter_uncertainty", parameter_uncertainty,
                                                          UNCERTAINTY)}

    def fit(self, returns, *, weights, dates, learning_window, sealed_dates) -> "FittedRegime":
        if self.settings["state_law"] == "student_t":
            raise FitRefused("unsupported", "The regime-switch repo fits normal states only (hmm.py); t states can "
                             "be stated with direct() but not fitted.", "student_t", "state_law='normal'")
        data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=50)
        if data.values.shape[1] != 1:
            raise FitRefused("too_many_assets", "regime_switch fits one series (the repo's HMM is univariate).",
                             data.values.shape[1], 1)
        x = np.ascontiguousarray(data.values[:, 0])
        w = check_weights(weights, x.size)
        if w is None:
            params = _estimate(x, self.settings, self.settings["start_seed"], with_errors=True)
        else:
            params = _weighted_estimate(x, self.settings, self.settings["start_seed"], w, with_errors=True)
        states, spikes = _states_text(params)
        record = {"method": "Baum-Welch, regime-switch repo hmm.fit (read-only import)", "settings": self.settings,
                  "mu": params["mu"].tolist(), "var": params["var"].tolist(), "G": params["G"].tolist(),
                  "delta_fitted": params["delta"].tolist(), "stationary": params["stationary"].tolist(),
                  "loglik": params["loglik"], "robust_errors": params["errors"], "states": states,
                  "non_persistent_states": spikes, "n_dates": x.size,
                  "repo": str(REGIME_REPO), "weights": weights_record(w, x.size)}
        if w is not None:
            record["method"] += "; weighted per-step predictive likelihood maximised from it (S10)"
            record["weighted_search"] = params["weighted_search"]
            if "baum_welch_start" in params:
                record["baum_welch_start"] = params["baum_welch_start"]
        return FittedRegime(params=params, n_fit_dates=x.size, weights=w,
                            card=self._card(data.time_step, data.learning_window, params, w),
                            fit_record=record, n_assets=1, settings=self.settings)

    def direct(self, *, mu, sd, transition, time_step: str) -> "FittedRegime":
        mu = np.asarray(require("mu", mu), dtype=float)
        var = np.asarray(require("sd", sd), dtype=float) ** 2
        g = np.asarray(require("transition", transition), dtype=float)
        k = self.settings["n_states"]
        if mu.shape != (k,) or var.shape != (k,) or g.shape != (k, k) or not np.allclose(g.sum(axis=1), 1) \
                or np.any(g < 0) or np.any(var <= 0):
            raise FitRefused("bad_setting", "mu, sd and a row-stochastic transition matrix must match n_states.",
                             {"mu": mu.shape, "sd": var.shape, "transition": g.shape}, k)
        if self.settings["initial_state"] != "stationary":
            raise FitRefused("bad_setting", "A stated model has no filtered last state.", "last_filtered",
                             "stationary")
        params = {"mu": mu, "var": var, "G": g, "stationary": stationary(g), "nu": self.settings["nu"]}
        record = {"method": "stated directly", "mu": mu.tolist(), "var": var.tolist(), "G": g.tolist(),
                  "state_law": self.settings["state_law"], "nu": self.settings["nu"]}
        return FittedRegime(params=params, n_fit_dates=None, card=self._card(require("time_step", time_step), None,
                                                                             params),
                            fit_record=record, n_assets=1, settings=self.settings)

    def _card(self, time_step, window, params, weights=None):
        states, spikes = _states_text(params)
        bias = (f"{states}. Clustering inside a regime and the slow decay of absolute-return autocorrelation are "
                "not reproduced (Ryden et al. 1998); stays are geometric (S5); fitted parameters can vary a lot "
                "between stretches of data (S6). " + uncertainty_text(self.settings).capitalize() + ".")
        if spikes:
            bias += (f" Non-persistent state(s) {spikes} (P(stay) <= 0.5): likely a one-off outlier or spike state "
                     "(S6, repo N3), reported as fitted.")
        bias += weights_text(weights)
        start = ("the stationary state distribution (Hamilton 1989)" if self.settings["initial_state"] == "stationary"
                 else "the filtered state probabilities at the last fitted date")
        return make_card("regime_switch", self.settings, time_step=time_step,
                         discretization=f"exact on the grid: a Markov chain over rows started from {start}, "
                                        f"{self.settings['state_law']} draws per state",
                         known_bias=bias, learning_window=window)


class FittedRegime(ModelFitted):
    name = RegimeSwitch.name

    def _simulate(self, params, rng, n_steps):
        g = params["G"]
        k = g.shape[0]
        start = params["stationary"] if self.settings["initial_state"] == "stationary" else params["filtered_last"]
        cumulative = np.cumsum(g, axis=1)
        u = rng.random(n_steps)
        states = np.empty(n_steps, dtype=np.int64)
        states[0] = min(int(np.searchsorted(np.cumsum(start), u[0], side="right")), k - 1)
        for t in range(1, n_steps):
            states[t] = min(int(np.searchsorted(cumulative[states[t - 1]], u[t], side="right")), k - 1)
        if self.settings["state_law"] == "student_t":
            nu = params["nu"]
            z = rng.standard_t(nu, n_steps) * np.sqrt((nu - 2) / nu)
        else:
            z = rng.standard_normal(n_steps)
        self.last_states = states
        return (params["mu"][states] + np.sqrt(params["var"][states]) * z).reshape(-1, 1)

    def simulate_with_states(self, rng: np.random.Generator, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """A path and its true states, for the keeps-and-breaks checks."""
        out = self._simulate(self.params, rng, n_steps)
        return out, self.last_states.copy()

    def _refit(self, values):
        seed = int(self._refit_rng.integers(0, 2**31 - 1))
        x = np.ascontiguousarray(values[:, 0])
        if self.weights is None:
            return _estimate(x, self.settings, seed, with_errors=False)
        return _weighted_estimate(x, self.settings, seed, self.weights, with_errors=False)

    def _sample(self, rng, n_steps):
        self._refit_rng = rng  # A refit's start seed comes from the path's own stream (S2).
        return super()._sample(rng, n_steps)
