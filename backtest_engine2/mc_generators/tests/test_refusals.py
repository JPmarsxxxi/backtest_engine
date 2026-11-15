"""Acceptance 8: each refusal in SPEC section 6 is triggered here and names what it found.

Covered elsewhere and listed for the record: missing values, unordered dates (test_stage1_contract); sealed
and outside-window dates (test_contract A3); a matrix that is not positive definite (test_stage1_contract,
test_stage3); jump negative variance and no valid root (test_stage1_contract); nu <= 2 and nu not identified
(test_stage3); GJR variance that can go negative (test_stage4); block length >= data length and paths
longer than a permutation (test_stage2); a regime transition probability on its edge (test_stage4c).
"""
from __future__ import annotations

import numpy as np
import pytest

from mc_generators.base import FitRefused
from mc_generators.dcc import _second_step
from mc_generators.fitting import checked_minimize, t_em
from mc_generators.heavy import StudentT, scale_scores
from mc_generators.regime import RegimeSwitch
from mc_generators.fitting import numeric_jacobian

from .helpers import correlated_garch, fit_kwargs
from .test_stage4_volatility import _dcc, _garch


def _explosive_garch(seed: int, n: int = 1500) -> np.ndarray:
    """Made-up GARCH with alpha + beta = 1.03, started at h = 1 (no unconditional variance exists)."""
    rng = np.random.default_rng(seed)
    h, out = 1.0, np.empty(n)
    for t in range(n):
        out[t] = np.sqrt(h) * rng.standard_normal()
        h = 0.01 + 0.2 * out[t] ** 2 + 0.83 * h
    return out / out.std()


def test_garch_fit_refuses_persistence_of_one_or_more():
    with pytest.raises(FitRefused) as caught:
        _garch().fit(_explosive_garch(0), **fit_kwargs(1500))
    assert caught.value.code == "constraint"
    assert caught.value.found["persistence"] >= 1 and {"alpha", "beta"} <= set(caught.value.found)


def test_garch_fit_refuses_omega_on_its_edge():
    with pytest.raises(FitRefused) as caught:
        _garch().fit(_explosive_garch(1), **fit_kwargs(1500))
    assert caught.value.code == "constraint"
    assert any(text.startswith("omega at its lower limit") for text in caught.value.found["on_bound"])


@pytest.mark.parametrize("bad, key", [(dict(alpha=0.1, beta=0.95), "persistence"),
                                      (dict(alpha=-0.05, beta=0.9), "alpha"),
                                      (dict(alpha=0.05, beta=-0.1), "beta"),
                                      (dict(omega=0.0, alpha=0.05, beta=0.9), "omega")])
def test_garch_direct_refuses_each_constraint_with_its_values(bad, key):
    stated = dict(c=0, phi=0, omega=1e-6, gamma=0, time_step="1 day") | bad
    with pytest.raises(FitRefused) as caught:
        _garch().direct(**stated)
    assert caught.value.code == "constraint" and key in caught.value.found


def _random_walk_correlation_residuals(seed: int, n: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rho = np.tanh(np.cumsum(rng.standard_normal(n)) * 0.08)
    u = rng.standard_normal((n, 2))
    return np.column_stack([u[:, 0], rho * u[:, 0] + np.sqrt(1 - rho**2) * u[:, 1]])


def test_dcc_refuses_a_plus_b_on_one():
    """The second step the DCC fit runs on its standardized residuals: correlation that never reverts puts the
    maximum on a + b = 1, which is refused with the values (Engle 2002 sec. 3), not returned or stopped short."""
    eps = _random_walk_correlation_residuals(0)
    with pytest.raises(FitRefused) as caught:
        _second_step(eps, np.corrcoef(eps.T))
    found = caught.value.found
    assert caught.value.code == "constraint" and found["a_plus_b"] > 1 - 1e-6
    assert any("a + b = 1" in text for text in found["on_bound"])


def test_dcc_second_step_moves_off_its_start():
    """A trial point where R_t is singular must not end the search at the start (it once did: a = .05, b = .90)."""
    eps = _random_walk_correlation_residuals(4)
    fit = _second_step(eps, np.corrcoef(eps.T))
    assert fit["iterations"] > 1 and (fit["a"], fit["b"]) != pytest.approx((0.05, 0.90), abs=1e-6)


def test_dcc_fit_near_the_edge_keeps_the_fit_and_says_why_errors_are_missing():
    rng = np.random.default_rng(0)
    y = correlated_garch(rng, 3000, np.tanh(np.cumsum(rng.standard_normal(3000)) * 0.08))
    record = _dcc().fit(y, **fit_kwargs(3000)).fit_record
    assert record["a"] + record["b"] < 1
    assert record["two_step_errors"]["se"] is None and "positive definite" in record["two_step_errors"]["note"]


def test_optimizer_without_convergence_is_refused_with_its_message_and_iterations():
    rosenbrock = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
    with pytest.raises(FitRefused) as caught:
        checked_minimize(rosenbrock, np.array([-1.5, 2.0]), jac=None, bounds=[(None, None)] * 2, what="test",
                         max_iter=2)
    assert caught.value.code == "no_convergence"
    assert caught.value.found["iterations"] == 2 and caught.value.found["message"]


def test_t_em_without_convergence_is_refused():
    y = np.random.default_rng(3).standard_t(4, (500, 2))
    with pytest.raises(FitRefused) as caught:
        t_em(y, 4.0, max_iter=1)
    assert caught.value.code == "no_convergence" and caught.value.found["iterations"] == 1


def test_regime_fit_stopping_before_its_tolerance_is_refused():
    rng = np.random.default_rng(5)
    x = np.concatenate([0.007 * rng.standard_normal(300), 0.02 * rng.standard_normal(100),
                        0.007 * rng.standard_normal(300), 0.02 * rng.standard_normal(100)])
    spec = RegimeSwitch(n_states=2, state_law="normal", nu=None, n_starts=1, tolerance=1e-10, max_iter=2,
                        start_rule="kmeans", start_seed=1, initial_state="stationary", parameter_uncertainty="fixed")
    with pytest.raises(FitRefused) as caught:
        spec.fit(x, **fit_kwargs(800))
    assert caught.value.code == "no_convergence" and caught.value.found["max_iter"] == 2


# ------------------------------------------------------------------------------------------ 9b: t scale and nu SEs
def test_t_scale_scores_match_numerical_derivatives():
    rng = np.random.default_rng(3)
    k = 3
    y = rng.standard_t(5, (50, k))
    mu = np.array([0.1, -0.2, 0.0])
    a = rng.standard_normal((k, k))
    psi, nu = a @ a.T + np.eye(k), 6.0
    rows, cols = np.tril_indices(k)

    def log_density(theta):
        from scipy import special
        m = np.zeros((k, k))
        m[rows, cols] = theta[:-1]
        m = m + np.tril(m, -1).T
        v = theta[-1]
        chol = np.linalg.cholesky(m)
        d = np.sum(np.linalg.solve(chol, (y - mu).T) ** 2, axis=0)
        return (special.gammaln((v + k) / 2) - special.gammaln(v / 2) - k / 2 * np.log(np.pi * v)
                - np.log(np.diag(chol)).sum() - (v + k) / 2 * np.log1p(d / v))

    theta = np.concatenate([psi[rows, cols], [nu]])
    numeric = numeric_jacobian(log_density, theta)
    assert np.abs(numeric - scale_scores(y, mu, psi, nu, with_nu=True)).max() < 1e-6


def test_student_t_fit_reports_robust_errors_for_scale_and_nu():
    y = 0.01 * np.random.default_rng(4).standard_t(5, (2500, 2))
    record = StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed").fit(y, **fit_kwargs(2500)).fit_record
    se = record["scale_se_robust"]
    assert set(se) == {"psi_00", "psi_10", "psi_11", "nu"} and all(v > 0 for v in se.values())
    assert abs(record["nu"] - 5) < 4 * se["nu"]
    assert record["scale_se_observed_information"]["nu"] == pytest.approx(se["nu"], rel=0.3)
    fixed = StudentT(nu_rule="fixed", nu=5.0, parameter_uncertainty="fixed").fit(y, **fit_kwargs(2500)).fit_record
    assert "nu" not in fixed["scale_se_robust"] and "nu stated" in fixed["scale_se_note"]
