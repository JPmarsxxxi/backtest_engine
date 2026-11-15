"""Stage 3: gbm, student_t, merton_jump: exactness, fits, refusals. Precision law checks are in stage 5."""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import stream
from mc_generators.base import FitRefused
from mc_generators.gaussian import Gbm
from mc_generators.heavy import StudentT
from mc_generators.jumps import MertonJump

from .helpers import fit_kwargs


def test_gbm_direct_mean_and_variance_of_log_returns():
    sigma, mu = 0.2, 0.05
    dt = 1 / 252
    fitted = Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").direct(
        drift=[(mu - sigma**2 / 2) * dt], covariance=[[sigma**2 * dt]], time_step="1/252 year")
    out = fitted.sample(stream(1, "g", 0), n_steps=200_000)[:, 0]
    assert abs(out.mean() - (mu - sigma**2 / 2) * dt) < 4 * sigma * np.sqrt(dt) / np.sqrt(out.size)
    assert out.var() == pytest.approx(sigma**2 * dt, rel=0.02)


def test_gbm_singular_covariance_needs_the_eigen_route():
    data = np.random.default_rng(1).standard_normal((20, 40)) * 0.01
    with pytest.raises(FitRefused) as caught:
        Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(data, **fit_kwargs(20))
    assert caught.value.code == "not_positive_definite"
    fitted = Gbm(parameter_uncertainty="fixed", singular_covariance="eigen").fit(data, **fit_kwargs(20))
    assert fitted.fit_record["factor"]["rank"] == 19 and "rank 19" in fitted.card.discretization


def test_gbm_card_reports_drift_se_and_refit_per_path_differs():
    data = np.random.default_rng(2).standard_normal((500, 2)) * 0.01
    fixed = Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(data, **fit_kwargs(500))
    assert "barely pinned down" in fixed.card.known_bias
    assert fixed.fit_record["drift_se"][0] == pytest.approx(data[:, 0].std(ddof=1) / np.sqrt(500))
    refit = Gbm(parameter_uncertainty="refit_per_path", singular_covariance="refuse").fit(data, **fit_kwargs(500))
    a = fixed.sample(stream(4, "r", 0), n_steps=50)
    b = refit.sample(stream(4, "r", 0), n_steps=50)
    assert not np.allclose(a, b)


def test_one_asset_works_for_multi_asset_models():
    data = np.random.default_rng(3).standard_normal(400) * 0.01
    for spec in (Gbm(parameter_uncertainty="fixed", singular_covariance="refuse"),):
        assert spec.fit(data, **fit_kwargs(400)).sample(stream(1, "o", 0), n_steps=5).shape == (5, 1)


def test_student_t_recovers_nu_and_covariance():
    rng = np.random.default_rng(5)
    cov = np.array([[1.0, 0.4], [0.4, 2.0]]) * 1e-4
    nu = 5.0
    psi = cov * (nu - 2) / nu
    y = rng.multivariate_normal([0, 0], psi, 6000) / np.sqrt(rng.chisquare(nu, 6000) / nu)[:, None]
    fitted = StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed").fit(y, **fit_kwargs(6000))
    assert 4.0 < fitted.fit_record["nu"] < 6.5
    assert np.allclose(fitted.fit_record["covariance"], cov, rtol=0.15)
    assert fitted.fit_record["nu_profile"]["local_maxima_on_grid"] >= 1


def test_student_t_refuses_normal_data_and_nu_at_most_two():
    y = np.random.default_rng(6).standard_normal((3000, 1))
    with pytest.raises(FitRefused) as caught:
        StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed").fit(y, **fit_kwargs(3000))
    assert caught.value.code == "not_identified"
    with pytest.raises(FitRefused) as caught:
        StudentT(nu_rule="fixed", nu=2.0, parameter_uncertainty="fixed")
    assert caught.value.code == "constraint"


def test_student_t_direct_has_the_stated_covariance():
    fitted = StudentT(nu_rule="fixed", nu=6.0, parameter_uncertainty="fixed").direct(
        mean=[0.0], covariance=[[1e-4]], time_step="1 day")
    out = fitted.sample(stream(7, "t", 0), n_steps=400_000)
    assert out.var() == pytest.approx(1e-4, rel=0.03)


def _press(rng, n, lam=0.3, theta=-0.01, s1=0.004, s2=0.02):
    counts = rng.poisson(lam, n)
    return s1 * rng.standard_normal(n) + counts * theta + np.sqrt(counts) * s2 * rng.standard_normal(n)


def test_merton_fit_recovers_press_parameters_on_long_data():
    y = _press(np.random.default_rng(8), 200_000)
    fitted = MertonJump(jump_dependence="independent", drift_form="log_drift", parameter_uncertainty="fixed",
                        singular_covariance="refuse").fit(y, **fit_kwargs(y.size))
    rec = fitted.fit_record
    assert rec["jump_rate_lambda"][0] == pytest.approx(0.3, rel=0.2)
    assert rec["jump_mean_theta"][0] == pytest.approx(-0.01, rel=0.2)
    assert rec["log_drift_m"] == [0.0] and len(rec["se_delta_method"][0]) == 4


def test_merton_common_fit_is_refused_but_direct_works():
    spec = MertonJump(jump_dependence="common", drift_form="log_drift", parameter_uncertainty="fixed",
                      singular_covariance="refuse")
    with pytest.raises(FitRefused) as caught:
        spec.fit(np.zeros((50, 2)), **fit_kwargs(50))
    assert caught.value.code == "unsupported"
    fitted = spec.direct(drift=0.0, diffusion_covariance=np.eye(2) * 1e-4, jump_rate=0.0, jump_mean=0.0,
                         jump_sd=0.0, time_step="1 day", common_rate=0.2, common_mean=[-0.02, -0.02],
                         common_covariance=[[1e-4, 0.9e-4], [0.9e-4, 1e-4]])
    out = fitted.sample(stream(9, "c", 0), n_steps=100_000)
    assert np.corrcoef(out.T)[0, 1] > 0.3  # Shared jumps link the assets.


def test_merton_expected_return_form_matches_eq3():
    """E[S_{t+1}/S_t] = exp(alpha) per step when the drift is Merton's alpha (eq. 2-3)."""
    alpha = 0.001
    fitted = MertonJump(jump_dependence="independent", drift_form="expected_return", parameter_uncertainty="fixed",
                        singular_covariance="refuse").direct(
        drift=alpha, diffusion_covariance=[[1e-4]], jump_rate=0.1, jump_mean=-0.03, jump_sd=0.02, time_step="1 day")
    growth = np.exp(fitted.sample(stream(10, "e", 0), n_steps=1_000_000)[:, 0])
    assert abs(growth.mean() - np.exp(alpha)) < 4 * growth.std() / np.sqrt(growth.size)


def test_merton_refuses_unsupported_data():
    y = np.random.default_rng(11).standard_normal(300) * 0.01  # Normal data: the cumulant match fails.
    with pytest.raises(FitRefused) as caught:
        MertonJump(jump_dependence="independent", drift_form="log_drift", parameter_uncertainty="fixed",
                   singular_covariance="refuse").fit(y, **fit_kwargs(300))
    assert caught.value.code in ("negative_variance", "no_valid_root")
