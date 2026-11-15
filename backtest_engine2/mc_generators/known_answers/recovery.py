"""SPEC 5.3 item 2: recovery. Simulate from known parameters, fit, report bias, coverage of the reported
standard errors, and the share of fits refused. Reported, not gated (SPEC section 9, answer 6).

Each repetition draws its data and fits it on its own mc_standard stream. A refused fit is a failed
repetition with its reason, so the refusal share is exact and every refusal can be replayed.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from mc_standard import bias_error, mean_error, rate_interval, run_repetitions

from .common import fit, garch_path, press, spec_for

RUNS = 1900


def _run(fn, namespace, runs, workers, seed):
    return run_repetitions(fn, master_seed=seed, namespace=f"recovery/{namespace}", count=runs, workers=workers,
                           max_failed_share=1.0, guard=None)


def _refusals(run) -> dict:
    reasons = {}
    for f in run.failures:
        code = f["reason"].split("]")[0].split("[")[-1] if "[" in f["reason"] else f["reason"][:60]
        reasons[code] = reasons.get(code, 0) + 1
    rate = rate_interval(run.failed, run.attempted, confidence=0.99) if run.attempted else None
    return {"refused": run.failed, "attempted": run.attempted, "by_reason": reasons,
            "refused_share": None if rate is None else rate.to_dict()}


def _bias(values, truth):
    return bias_error(np.asarray(values), truth=truth, confidence=0.99).to_dict() if len(values) > 1 else None


def _cover(flags):
    """Share of fits whose 95% interval (estimate +- 1.96 SE) holds the truth. NO_SE marks a fit that gave no
    standard error; those are left out and counted beside the rate."""
    flags = np.asarray(flags, dtype=float)
    given = flags[flags != NO_SE]
    if not given.size:
        return None
    out = rate_interval(int(given.sum()), given.size, confidence=0.99).to_dict()
    out["fits_without_se"] = int(flags.size - given.size)
    return out


NO_SE = -1.0  # Not NaN: run_repetitions fails a repetition whose result is not finite.


def _covers(estimate, se, truth) -> float:
    """1.0 if truth is inside estimate +- 1.96 se, 0.0 if not, NO_SE if no standard error was given."""
    if se is None or not np.isfinite(se):
        return NO_SE
    return float(abs(estimate - truth) <= 1.96 * se)


# ------------------------------------------------------------------------------------------ gbm
def _gbm_rep(n, rng, k):
    drift, sd = 0.0003, 0.01
    rec = fit(spec_for("gbm"), drift + sd * rng.standard_normal((n, 1))).fit_record
    est, se = rec["drift_log_per_step"][0], rec["drift_se"][0]
    return [est, float(abs(est - drift) <= 1.96 * se), rec["covariance"][0][0], se / drift]


def gbm(*, runs, workers, seed):
    out = {}
    for n in (250, 2500):
        run = _run(partial(_gbm_rep, n), f"gbm/{n}", runs, workers, seed)
        v = run.values
        out[f"n={n}"] = {"drift_bias": _bias(v[:, 0], 0.0003), "drift_se_coverage_95": _cover(v[:, 1]),
                         "variance_bias": _bias(v[:, 2], 1e-4),
                         "se_over_drift": mean_error(v[:, 3], sampling="plain", confidence=0.99).to_dict(),
                         **_refusals(run)}
    return {"truth": {"drift": 0.0003, "sd": 0.01}, "results": out}


# ------------------------------------------------------------------------------------------ student_t
def _t_rep(n, rng, k):
    nu, scale = 5.0, 0.01
    y = scale * rng.standard_t(nu, (n, 1))
    rec = fit(spec_for("student_t"), y).fit_record
    se = rec["mu_se_robust"][0]
    maxima = rec["nu_profile"]["local_maxima_on_grid"]
    scale_se = rec["scale_se_robust"] or {}
    cover = lambda value, key, truth: float(key in scale_se and abs(value - truth) <= 1.96 * scale_se[key])
    return [rec["nu"], float(abs(rec["mu"][0]) <= 1.96 * se), float(maxima > 1),
            cover(rec["scale_psi"][0][0], "psi_00", scale**2), cover(rec["nu"], "nu", nu)]


def student_t(*, runs, workers, seed):
    out = {}
    for n in (250, 2500):
        run = _run(partial(_t_rep, n), f"student_t/{n}", runs, workers, seed)
        v = run.values
        out[f"n={n}"] = {"nu_bias": _bias(v[:, 0], 5.0) if run.completed else None,
                         "nu_median": float(np.median(v[:, 0])) if run.completed else None,
                         "mu_se_coverage_95": _cover(v[:, 1]) if run.completed else None,
                         "more_than_one_profile_maximum": _cover(v[:, 2]) if run.completed else None,
                         "psi_se_coverage_95": _cover(v[:, 3]) if run.completed else None,
                         "nu_se_coverage_95": _cover(v[:, 4]) if run.completed else None,
                         **_refusals(run)}
    return {"truth": {"nu": 5.0, "mu": 0.0, "scale": 0.01},
            "note": "refusals include nu at the grid's top (not identified) and nu at the 2.02 limit (nu <= 2, M4)",
            "results": out}


# ------------------------------------------------------------------------------------------ merton (Press)
PRESS_CASES = {"monthly_360": dict(n=360, lam=0.5, theta=-0.02, s1=0.03, s2=0.04),
               "daily_2500": dict(n=2500, lam=0.05, theta=-0.02, s1=0.01, s2=0.03)}


def _press_rep(case, rng, k):
    c = PRESS_CASES[case]
    rec = fit(spec_for("merton_jump"), press(rng, c["n"], lam=c["lam"], theta=c["theta"], s1=c["s1"],
                                             s2=c["s2"])).fit_record
    lam, se = rec["jump_rate_lambda"][0], rec["se_delta_method"][0]
    covered = float(se is not None and abs(lam - c["lam"]) <= 1.96 * se[0])
    return [lam, rec["jump_mean_theta"][0], covered]


def merton_jump(*, runs, workers, seed):
    out = {}
    for case, c in PRESS_CASES.items():
        run = _run(partial(_press_rep, case), f"merton/{case}", runs, workers, seed)
        v = run.values
        lam = v[:, 0] if run.completed else np.array([])
        out[case] = {"truth": c, "lambda_bias": _bias(lam, c["lam"]),
                     "lambda_range_10_90": np.quantile(lam, [0.1, 0.9]).tolist() if lam.size else None,
                     "theta_bias": _bias(v[:, 1], c["theta"]) if run.completed else None,
                     "lambda_se_coverage_95": _cover(v[:, 2]) if run.completed else None, **_refusals(run)}
    return {"note": "refusals are negative variances or no admissible root; Press zeroed them, this build refuses",
            "results": out}


# ------------------------------------------------------------------------------------------ garch (V2, V9)
GARCH_CASES = {"normal": dict(omega=0.05, alpha=0.10, beta=0.85, dof=None),
               "t5": dict(omega=0.05, alpha=0.10, beta=0.85, dof=5),
               "near_integrated_0.98": dict(omega=0.02, alpha=0.08, beta=0.90, dof=None),
               "near_integrated_0.99": dict(omega=0.01, alpha=0.05, beta=0.94, dof=None)}


def _garch_rep(case, n, rng, k):
    c = GARCH_CASES[case]
    y = garch_path(rng, n, omega=c["omega"], alpha=c["alpha"], beta=c["beta"], dof=c["dof"], burn=1000)
    a = fit(spec_for("garch"), y).fit_record["assets"][0]
    se = a["se_robust"] or {}
    cover = lambda name, key, truth: float(key in se and abs(a[name] - truth) <= 1.96 * se[key])
    return [a["alpha"], a["beta"], a["persistence"], cover("alpha", "a_free", c["alpha"]),
            cover("beta", "beta", c["beta"])]


def _garch_t_rep(n, rng, k):
    c = GARCH_CASES["t5"]
    y = garch_path(rng, n, omega=c["omega"], alpha=c["alpha"], beta=c["beta"], dof=c["dof"], burn=1000)
    a = fit(spec_for("garch", innovation="student_t", nu_rule="fit"), y).fit_record["assets"][0]
    se = (a.get("nu_se") or {}).get("se")
    return [a["nu"], _covers(a["nu"], se, c["dof"])]


def garch(*, runs, workers, seed):
    out = {}
    for n in (250, 2500):
        run = _run(partial(_garch_t_rep, n), f"garch/t5_t_innovation/{n}", runs, workers, seed)
        v = run.values
        ok = run.completed > 1
        out[f"t5_t_innovation/n={n}"] = {
            "truth": {**GARCH_CASES["t5"], "innovation": "student_t, nu fitted"},
            "nu_bias": _bias(v[:, 0], GARCH_CASES["t5"]["dof"]) if ok else None,
            "nu_two_step_se_coverage_95": _cover(v[:, 1]) if ok else None, **_refusals(run)}
    for case, c in GARCH_CASES.items():
        for n in (250, 2500):
            run = _run(partial(_garch_rep, case, n), f"garch/{case}/{n}", runs, workers, seed)
            v = run.values
            ok = run.completed > 1
            out[f"{case}/n={n}"] = {
                "truth": c, "alpha_bias": _bias(v[:, 0], c["alpha"]) if ok else None,
                "beta_bias": _bias(v[:, 1], c["beta"]) if ok else None,
                "persistence_bias": _bias(v[:, 2], c["alpha"] + c["beta"]) if ok else None,
                "alpha_robust_se_coverage_95": _cover(v[:, 3]) if ok else None,
                "beta_robust_se_coverage_95": _cover(v[:, 4]) if ok else None, **_refusals(run)}
    return {"note": "Gaussian QML with robust SEs; refusals include fits breaking alpha + beta < 1 or on a bound",
            "results": out}


# ------------------------------------------------------------------------------------------ dcc (Engle's design)
ENGLE_PATHS = {"constant": lambda t: np.full(t.size, 0.9), "sine": lambda t: 0.5 + 0.4 * np.cos(2 * np.pi * t / 200),
               "fast_sine": lambda t: 0.5 + 0.4 * np.cos(2 * np.pi * t / 20),
               "step": lambda t: np.where(t > 500, 0.4, 0.9), "ramp": lambda t: np.mod(t / 200, 1.0)}


def _in_sample_rho(params) -> np.ndarray:
    eps, s, a, b = params["eps"], params["s"], params["a"], params["b"]
    q = s.copy()
    out = np.empty(eps.shape[0])
    for t in range(eps.shape[0]):
        if t > 0:
            q = (1 - a - b) * s + a * np.outer(eps[t - 1], eps[t - 1]) + b * q
        out[t] = q[0, 1] / np.sqrt(q[0, 0] * q[1, 1])
    return out


def _dcc_rep(path, rng, k):
    from .keeps_breaks import _engle_paths
    t = np.arange(1000)
    rho = np.clip(ENGLE_PATHS[path](t), -0.999, 0.999)  # The ramp touches 1; R must stay positive definite.
    fitted = fit(spec_for("dcc"), _engle_paths(rng, 1000, rho))
    estimate = _in_sample_rho(fitted.params)
    se = fitted.fit_record["two_step_errors"]["se"]
    return [float(np.mean(np.abs(estimate - rho))), fitted.params["a"], fitted.params["b"],
            float(se is not None and se["a"] > 0)]


# Data drawn from DCC itself, so (a, b) has a true value and the two-step errors can be scored (9b). Truth:
# Engle (2002) Table, DM/ITL, DCC LL MR: a = .0991, b = .863885; his design's GARCH series (sec. 5);
# S off-diagonal 0.5, the centre of his sine path. Normal shocks, and t(5) shocks for nu (5 as in garch's t5).
DCC_TRUTH = {"a": 0.0991, "b": 0.863885, "s01": 0.5,
             "garch": [dict(omega=0.01, alpha=0.05, beta=0.94), dict(omega=0.5, alpha=0.2, beta=0.5)]}


def dcc_true_path(rng, n, dof=None, burn=200):
    from ..fitting import dcc_simulate
    total = n + burn
    z = rng.standard_normal((total, 2))
    if dof is not None:  # One shared chi-square: a multivariate t, scaled to unit variance.
        z = z / np.sqrt(rng.chisquare(dof, total) / dof)[:, None] * np.sqrt((dof - 2) / dof)
    s = np.array([[1.0, DCC_TRUTH["s01"]], [DCC_TRUTH["s01"], 1.0]])
    eps, _ = dcc_simulate(z, s, DCC_TRUTH["a"], DCC_TRUTH["b"], s.copy())
    return np.column_stack([garch_path(rng, n, burn=burn, shocks=eps[:, i:i + 1], **g)
                            for i, g in enumerate(DCC_TRUTH["garch"])])


def _dcc_true_rep(n, dof, rng, k):
    over = {} if dof is None else {"innovation": "student_t", "nu_rule": "fit"}
    record = fit(spec_for("dcc", **over), dcc_true_path(rng, n, dof)).fit_record
    se = record["two_step_errors"]["se"] or {}
    row = [record["a"], record["b"], _covers(record["a"], se.get("a"), DCC_TRUTH["a"]),
           _covers(record["b"], se.get("b"), DCC_TRUTH["b"])]
    for asset, truth in zip(record["assets"], DCC_TRUTH["garch"]):
        robust = asset["se_robust"] or {}
        row += [_covers(asset["alpha"], robust.get("a_free"), truth["alpha"]),
                _covers(asset["beta"], robust.get("beta"), truth["beta"])]
    if dof is not None:
        row += [record["nu"], _covers(record["nu"], (record["nu_se"] or {}).get("se"), dof)]
    return row


def dcc(*, runs, workers, seed):
    out = {}
    for dof, lengths in ((None, (250, 1000, 2500)), (5, (250, 2500))):
        for n in lengths:
            label = f"dcc_truth{'' if dof is None else '_t5'}/n={n}"
            run = _run(partial(_dcc_true_rep, n, dof), f"dcc/{label}", runs, workers, seed)
            v = run.values
            ok = run.completed > 1
            row = {"truth": {**DCC_TRUTH, "dof": dof}}
            if ok:
                row.update({"a_bias": _bias(v[:, 0], DCC_TRUTH["a"]), "b_bias": _bias(v[:, 1], DCC_TRUTH["b"]),
                            "a_two_step_se_coverage_95": _cover(v[:, 2]),
                            "b_two_step_se_coverage_95": _cover(v[:, 3])})
                for i in range(2):
                    row[f"asset{i}_alpha_robust_se_coverage_95"] = _cover(v[:, 4 + 2 * i])
                    row[f"asset{i}_beta_robust_se_coverage_95"] = _cover(v[:, 5 + 2 * i])
                if dof is not None:
                    row.update({"nu_bias": _bias(v[:, 8], dof), "nu_two_step_se_coverage_95": _cover(v[:, 9])})
            out[label] = {**row, **_refusals(run)}
    for path in ENGLE_PATHS:
        run = _run(partial(_dcc_rep, path), f"dcc/{path}", runs, workers, seed)
        v = run.values
        ok = run.completed > 1
        out[path] = {"mean_abs_correlation_error": mean_error(v[:, 0], sampling="plain", confidence=0.99).to_dict()
                     if ok else None,
                     "a_median": float(np.median(v[:, 1])) if ok else None,
                     "b_median": float(np.median(v[:, 2])) if ok else None, **_refusals(run)}
    return {"design": "Engle (2002) sec. 5: h1 = .01 + .05 r^2 + .94 h, h2 = .5 + .2 r^2 + .5 h, 1,000 rows; "
                      "ramp clipped at 0.999",
            "note": "DCC is wrong by construction on Engle's paths, so they measure tracking error, not recovery (M1); "
                    "the dcc_truth rows draw from DCC itself and score the two-step errors' coverage (9b)",
            "results": out}


# ------------------------------------------------------------------------------------------ regime (repo truth)
def _regime_rep(n, rng, k):
    from ..regime import _hmm, repo_module
    sim = repo_module("sim")  # Guarded: nothing is written into the repo.
    truth = sim.markov_switching_gaussian(n, int(rng.integers(0, 2**31 - 1)))  # The repo seeds from an integer.
    fitted = fit(spec_for("regime_switch", start_seed=int(rng.integers(0, 2**31 - 1))), truth.log_returns)
    p = fitted.params
    order = np.argsort(p["var"])  # Low-variance state first, as the repo labels state 0.
    hmm = _hmm()
    path = hmm.viterbi(truth.log_returns, p["mu"], p["var"], p["G"], p["delta"])
    labels = np.argsort(order)[path]
    accuracy = float(np.mean(labels == truth.states))
    stay = np.diag(p["G"])[order]
    se = p["errors"]["se"] or {}
    cover = []
    for j in range(2):  # Truth state j is fitted state order[j]; the other state is order[1 - j].
        f, other = order[j], order[1 - j]
        cover += [_covers(p["mu"][f], se.get(f"mu_{f}"), truth.mu[j]),
                  _covers(p["var"][f], se.get(f"var_{f}"), truth.sigma[j] ** 2),
                  _covers(p["G"][f, other], se.get(f"G_{f}{other}"), 1 - truth.p_stay[j])]
    return [accuracy, *(stay - truth.p_stay), *(p["mu"][order] - truth.mu), *(np.sqrt(p["var"][order]) - truth.sigma),
            *cover]


def regime_switch(*, runs, workers, seed):
    out = {}
    names = ["state_accuracy", "stay0_error", "stay1_error", "mu0_error", "mu1_error", "sd0_error", "sd1_error"]
    for n in (250, 2500):
        run = _run(partial(_regime_rep, n), f"regime/{n}", runs, workers, seed)
        v = run.values
        out[f"n={n}"] = ({name: mean_error(v[:, j], sampling="plain", confidence=0.99).to_dict()
                          for j, name in enumerate(names)} if run.completed > 1 else {})
        if run.completed > 1:
            out[f"n={n}"].update({f"{name}_robust_se_coverage_95": _cover(v[:, len(names) + j]) for j, name in
                                  enumerate(["mu0", "var0", "leave0", "mu1", "var1", "leave1"])})
        out[f"n={n}"].update(_refusals(run))
    return {"truth": "regime-switch sim.markov_switching_gaussian benchmark (mu .0006/-.0008, sd .007/.018, "
                     "stay .996/.985)", "results": out}


TASKS = {"gbm": gbm, "student_t": student_t, "merton_jump": merton_jump, "garch": garch, "dcc": dcc,
         "regime_switch": regime_switch}
