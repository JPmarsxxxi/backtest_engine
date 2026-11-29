"""SPEC 5.3 item 1: law checks against closed forms, at mc_standard precision (acceptance 6 and 9).

Each check is a stated model simulated `runs` times, one mc_standard stream per run. A mean is compared
with its closed form through its 99% interval; a rate (a KS test's rejections at 5%) goes through
mc_standard's gate as a false-alarm rate. Nothing is loosened to pass: a miss is reported with its numbers.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from mc_standard import gate_rate, mean_error, quantile_interval, run_repetitions

from .common import spec_for

RUNS = 1900  # mc_standard's target for rates; means use the same count.


def _mean_check(name, values, closed_form) -> dict:
    estimate = mean_error(values, sampling="plain", confidence=0.99)
    return {"check": name, "closed_form": closed_form, "estimate": estimate.to_dict(),
            "passed": bool(estimate.lower <= closed_form <= estimate.upper),
            "rule": "the closed form lies inside the estimate's 99% interval"}


def _rate_check(name, rejections, n) -> dict:
    gate = gate_rate(int(rejections), int(n), measure="false_alarm", nominal=0.05)
    return {"check": name, "gate": gate.to_dict(), "passed": gate.outcome in ("pass", "too_cautious"),
            "rule": "KS rejection rate at 5% through mc_standard's gate (exact 99% interval)"}


def _run(fn, namespace, runs, workers, seed):
    run = run_repetitions(fn, master_seed=seed, namespace=f"laws/{namespace}", count=runs, workers=workers,
                          max_failed_share=0.0, guard=None)
    return run.values


# ------------------------------------------------------------------------------------------ gbm (P4)
GBM = {"mu": 0.08, "sigma": 0.25, "dt": 1 / 252, "steps": 252}


def _gbm_rep(rng, k):
    p = GBM
    fitted = spec_for("gbm").direct(drift=[(p["mu"] - p["sigma"] ** 2 / 2) * p["dt"]],
                                    covariance=[[p["sigma"] ** 2 * p["dt"]]], time_step="1/252 year")
    r = fitted.sample(rng, n_steps=p["steps"])[:, 0]
    scaled = (r - (p["mu"] - p["sigma"] ** 2 / 2) * p["dt"]) / (p["sigma"] * math.sqrt(p["dt"]))
    return [r.mean(), r.var(ddof=1), float(stats.kstest(scaled, "norm").pvalue <= 0.05), math.exp(r.sum())]


def gbm_checks(*, runs, workers, seed) -> list[dict]:
    p = GBM
    v = _run(_gbm_rep, "gbm", runs, workers, seed)
    growth = v[:, 3]
    median = quantile_interval(growth, 0.5, confidence=0.99)
    median_closed = math.exp((p["mu"] - p["sigma"] ** 2 / 2) * p["dt"] * p["steps"])
    return [_mean_check("gbm: mean log return per step", v[:, 0], (p["mu"] - p["sigma"] ** 2 / 2) * p["dt"]),
            _mean_check("gbm: variance of log returns per step", v[:, 1], p["sigma"] ** 2 * p["dt"]),
            _rate_check("gbm: normality of standardized log returns (KS)", v[:, 2].sum(), len(v)),
            _mean_check("gbm: mean growth E[S_T/S_0] = exp(mu T) (P4)", growth, math.exp(p["mu"] * p["dt"] * p["steps"])),
            {"check": "gbm: median growth = exp((mu - sigma^2/2) T) (P4)", "closed_form": median_closed,
             "estimate": median.to_dict(), "passed": bool(median.lower <= median_closed <= median.upper),
             "rule": "the closed form lies inside the order-statistic 99% interval"}]


# ------------------------------------------------------------------------------------------ merton (P8, P12)
MERTON = {"alpha": 0.0008, "s1": 0.008, "lam": 0.1, "theta": -0.03, "s2": 0.02, "steps": 500}


def _merton_model(form):
    p = MERTON
    return spec_for("merton_jump", drift_form=form).direct(
        drift=p["alpha"] if form == "expected_return" else 0.0, diffusion_covariance=[[p["s1"] ** 2]],
        jump_rate=p["lam"], jump_mean=p["theta"], jump_sd=p["s2"], time_step="1 row")


def _merton_rep(rng, k):
    p = MERTON
    r = _merton_model("log_drift").sample(rng, n_steps=p["steps"])[:, 0]
    ns = np.arange(0, 25)
    w = stats.poisson.pmf(ns, p["lam"])
    cdf = lambda x: np.sum(w[None, :] * stats.norm.cdf((x[:, None] - ns * p["theta"])
                                                       / np.sqrt(p["s1"] ** 2 + ns * p["s2"] ** 2)), axis=1)
    reject = float(stats.kstest(r, cdf).pvalue <= 0.05)
    growth = np.exp(_merton_model("expected_return").sample(rng, n_steps=p["steps"])[:, 0]).mean()
    return [reject, growth, r.mean()]


def merton_checks(*, runs, workers, seed) -> list[dict]:
    p = MERTON
    v = _run(_merton_rep, "merton", runs, workers, seed)
    return [_rate_check("merton: one-step law is Press's Poisson mixture of normals (KS, eq. II.7)", v[:, 0].sum(), len(v)),
            _mean_check("merton: E[S_{t+1}/S_t] = exp(alpha) with the compensated drift (eq. 2-3)", v[:, 1],
                        math.exp(p["alpha"])),
            _mean_check("merton: mean log return = m + lambda theta (Press II.5)", v[:, 2], p["lam"] * p["theta"])]


# ------------------------------------------------------------------------------------------ t (M2)
T_LAW = {"nu": 5.0, "var": 1e-4, "steps": 500}


def _t_rep(rng, k):
    p = T_LAW
    fitted = spec_for("student_t", nu_rule="fixed", nu=p["nu"]).direct(mean=[0.0], covariance=[[p["var"]]],
                                                                       time_step="1 row")
    y = fitted.sample(rng, n_steps=p["steps"])[:, 0]
    scale = math.sqrt(p["var"] * (p["nu"] - 2) / p["nu"])
    reject = float(stats.kstest(y / scale, stats.t(p["nu"]).cdf).pvalue <= 0.05)
    return [reject, y.var(ddof=1)]


def t_checks(*, runs, workers, seed) -> list[dict]:
    v = _run(_t_rep, "student_t", runs, workers, seed)
    return [_rate_check("student_t: margins follow t(nu) with the stated scale, so the tail index is nu (KS)",
                        v[:, 0].sum(), len(v)),
            _mean_check("student_t: variance equals the stated covariance", v[:, 1], T_LAW["var"])]


# ------------------------------------------------------------------------------------------ garch (V1)
GARCH = {"omega": 0.2, "alpha": 0.1, "beta": 0.6, "steps": 2000}


def _garch_rep(rng, k):
    p = GARCH
    fitted = spec_for("garch", burn_in=300).direct(c=0.0, phi=0.0, omega=p["omega"], alpha=p["alpha"], gamma=0.0,
                                                   beta=p["beta"], time_step="1 row")
    e = fitted.sample(rng, n_steps=p["steps"])[:, 0]
    return [np.mean(e**2), np.mean(e**4)]


def garch_checks(*, runs, workers, seed) -> list[dict]:
    p = GARCH
    a, b, w = p["alpha"], p["beta"], p["omega"]
    v = _run(_garch_rep, "garch", runs, workers, seed)
    variance = w / (1 - a - b)
    fourth = 3 * w**2 * (1 + a + b) / ((1 - a - b) * (1 - b**2 - 2 * a * b - 3 * a**2))
    return [_mean_check("garch: unconditional variance omega/(1-alpha-beta) (Theorem 1)", v[:, 0], variance),
            _mean_check("garch: fourth moment, Bollerslev Theorem 2 closed form (condition "
                        f"{3 * a**2 + 2 * a * b + b**2:.3f} < 1)", v[:, 1], fourth)]


# ------------------------------------------------------------------------------------------ dcc (M1)
DCC = {"a": 0.05, "b": 0.90, "rho": 0.5, "steps": 3000}


def _dcc_rep(rng, k):
    """The simulator's law for a stated (a, b, S): R_t stays positive definite; Q's long-run mean is S."""
    from ..fitting import dcc_simulate
    p = DCC
    s = np.array([[1.0, p["rho"]], [p["rho"], 1.0]])
    eps, rho = dcc_simulate(rng.standard_normal((p["steps"], 2)), s, p["a"], p["b"], s)
    q = s.copy()
    q01 = []
    for t in range(p["steps"]):
        q01.append(q[0, 1])
        q = (1 - p["a"] - p["b"]) * s + p["a"] * np.outer(eps[t], eps[t]) + p["b"] * q
    identity = np.mean(q01) - ((1 - p["a"] - p["b"]) * p["rho"] + p["a"] * np.mean(rho)) / (1 - p["b"])
    return [float(np.max(np.abs(rho))), float(np.mean(q01)), float(np.mean(rho)), float(identity)]


def dcc_checks(*, runs, workers, seed) -> list[dict]:
    v = _run(_dcc_rep, "dcc", runs, workers, seed)
    pd_share = float(np.mean(v[:, 0] < 1))
    rho_gap = mean_error(v[:, 2] - DCC["rho"], sampling="plain", confidence=0.99)
    return [{"check": "dcc: R_t positive definite on every simulated step (|rho| < 1)", "share_of_paths": pd_share,
             "passed": pd_share == 1.0, "rule": "every path"},
            _mean_check("dcc: stationarity identity of eq. 23, E[Q] = ((1-a-b) S + a E[R]) / (1-b)", v[:, 3], 0.0),
            {"check": "dcc: long-run mean of Q_t minus S (reported: equals 0 only if E[R_t] = S, which it is not "
                      "exactly; SPEC 5.3's 'matches Qbar after rescaling' holds only approximately)",
             "estimate": mean_error(v[:, 1] - DCC["rho"], sampling="plain", confidence=0.99).to_dict(),
             "passed": None, "rule": "reported only"},
            {"check": "dcc: time-average of R_t's correlation minus S's (reported: R_t is Q_t rescaled, so its "
                      "mean equals S only approximately)", "estimate": rho_gap.to_dict(), "passed": None,
             "rule": "reported only: no closed form for the mean of R_t"}]


# ------------------------------------------------------------------------------------------ regime (S5)
def _regime_rep(rng, k):
    g = np.array([[0.98, 0.02], [0.05, 0.95]])
    fitted = spec_for("regime_switch").direct(mu=[0, 0], sd=[0.01, 0.03], transition=g, time_step="1 row")
    _, states = fitted.simulate_with_states(rng, 2000)
    return [float(states[0] == 1), float(np.mean(states == 1))]


def regime_checks(*, runs, workers, seed) -> list[dict]:
    v = _run(_regime_rep, "regime", runs, workers, seed)
    share = 0.02 / 0.07
    first = gate_rate(int(v[:, 0].sum()), len(v), measure="coverage", nominal=share)
    return [{"check": "regime: first state drawn from the stationary distribution (Hamilton 4.1)",
             "gate": first.to_dict(), "passed": first.outcome == "pass",
             "rule": "the rate of starting in state 1 matches pi_1 = 2/7 (exact 99% interval)"},
            _mean_check("regime: share of time in state 1 = pi_1", v[:, 1], share)]


CHECKS = {"gbm": gbm_checks, "merton_jump": merton_checks, "student_t": t_checks, "garch": garch_checks,
          "dcc": dcc_checks, "regime_switch": regime_checks}
