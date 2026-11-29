"""Stage 1: input checks, covariance routes, robust errors, likelihood derivatives, cumulant solve."""
from __future__ import annotations

import math

import numpy as np
import pytest

from mc_standard import CheckFailure, stream
from mc_generators import fitting as F
from mc_generators.base import FitRefused, prepare, require, to_prices

from .helpers import business_dates


def test_prepare_accepts_clean_input_and_describes_time_step():
    dates = business_dates(30)
    data = prepare(np.zeros(30), dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[])
    assert data.values.shape == (30, 1) and data.single_column_input
    assert "calendar gaps" in data.time_step and data.learning_window == (dates[0], dates[-1])


def test_sealed_date_raises_q6_even_outside_the_window():
    dates = business_dates(30)
    with pytest.raises(CheckFailure) as caught:
        prepare(np.zeros(30), dates=dates, learning_window=[dates[0], dates[10]], sealed_dates=[dates[20]])
    assert caught.value.rule_id == "Q6"
    with pytest.raises(CheckFailure) as caught:
        prepare(np.zeros(30), dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[[dates[5], dates[6]]])
    assert caught.value.rule_id == "Q6"


def test_dates_outside_window_raise_b3():
    dates = business_dates(30)
    with pytest.raises(CheckFailure) as caught:
        prepare(np.zeros(30), dates=dates, learning_window=[dates[1], dates[-1]], sealed_dates=[])
    assert caught.value.rule_id == "B3"


def test_missing_values_refused_with_dates_and_assets():
    dates = business_dates(10)
    values = np.zeros((10, 3))
    values[4, 2] = np.nan
    with pytest.raises(FitRefused) as caught:
        prepare(values, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[])
    assert caught.value.code == "missing_values"
    assert caught.value.found["first"][0] == {"date": dates[4], "asset": 2}


def test_unstated_judgement_values_raise_q7():
    with pytest.raises(CheckFailure) as caught:
        require("innovation", None, ("normal",))
    assert caught.value.rule_id == "Q7"
    dates = business_dates(5)
    with pytest.raises(CheckFailure) as caught:
        prepare(np.zeros(5), dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=None)
    assert caught.value.rule_id == "Q7"


def test_unordered_dates_refused():
    dates = business_dates(5)
    with pytest.raises(FitRefused) as caught:
        prepare(np.zeros(5), dates=dates[::-1], learning_window=[dates[0], dates[-1]], sealed_dates=[])
    assert caught.value.code == "input_shape"


def test_covariance_routes():
    good = np.array([[1.0, 0.5], [0.5, 2.0]])
    factor = F.factor_covariance(good, singular_route="refuse", what="covariance")
    assert factor.method == "cholesky" and np.allclose(factor.matrix @ factor.matrix.T, good)
    x = np.random.default_rng(1).standard_normal((5, 10))  # 5 dates, 10 assets: rank at most 4.
    singular = np.cov(x, rowvar=False)
    with pytest.raises(FitRefused) as caught:
        F.factor_covariance(singular, singular_route="refuse", what="covariance")
    assert caught.value.code == "not_positive_definite"
    factor = F.factor_covariance(singular, singular_route="eigen", what="covariance")
    assert factor.rank == 4 and np.allclose(factor.matrix @ factor.matrix.T, singular, atol=1e-12)
    with pytest.raises(FitRefused) as caught:
        F.factor_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), singular_route="eigen", what="covariance")
    assert caught.value.code == "not_positive_definite"


def test_sandwich_matches_textbook_for_a_normal_mean():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(4000) * 2.0
    mu = y.mean()
    scores = ((y - mu) / 4.0).reshape(-1, 1)
    hessian = np.array([[-y.size / 4.0]])
    out = F.sandwich(hessian, scores)
    assert out["se"][0] == pytest.approx(y.std() / math.sqrt(y.size), rel=1e-6)


@pytest.mark.parametrize("ar1,asym,sign", [(False, False, 1), (True, False, 1), (False, True, 1), (True, True, -1)])
def test_garch_analytic_scores_match_numeric(ar1, asym, sign):
    rng = np.random.default_rng(4)
    r = rng.standard_normal(300) * 0.01
    theta = [0.0002] + ([0.05] if ar1 else []) + [2e-6, 0.06] + ([0.1] if asym else []) + [0.9]
    theta = np.array(theta)
    ll, scores, *_ , ok = F.garch_loglik(r, theta, ar1, asym, sign)
    assert ok
    numeric = F.numeric_jacobian(lambda x: F.garch_loglik(r, x, ar1, asym, sign)[0].sum(), theta, relative=1e-6)
    assert np.allclose(scores.sum(axis=0), numeric, rtol=1e-4, atol=1e-6 * np.abs(numeric).max())


def test_press_solve_recovers_population_cumulants():
    truth = (0.8, -0.02, 1e-4, 4e-4)
    k = F.jump_cumulants(*truth)
    out = F.press_solve(*k)
    assert out["lambda"] == pytest.approx(truth[0], rel=1e-8)
    assert out["theta"] == pytest.approx(truth[1], rel=1e-8)
    assert out["sigma1_sq"] == pytest.approx(truth[2], rel=1e-6)
    assert out["sigma2_sq"] == pytest.approx(truth[3], rel=1e-8)


def test_press_refuses_negative_variance_and_no_root():
    k = F.jump_cumulants(0.8, -0.02, 1e-4, 4e-4)
    with pytest.raises(FitRefused) as caught:
        F.press_solve(k[0], k[1] * 0.1, k[2], k[3])  # too little variance for the jumps: sigma1^2 < 0
    assert caught.value.code == "negative_variance"
    with pytest.raises(FitRefused) as caught:
        F.press_solve(0.0, 1.0, 0.0, 0.0)
    assert caught.value.code == "no_valid_root"


def test_t_em_recovers_scale_on_large_sample():
    rng = np.random.default_rng(5)
    nu, psi = 5.0, np.array([[1.0, 0.3], [0.3, 0.5]])
    z = rng.multivariate_normal([0, 0], psi, 20000) / np.sqrt(rng.chisquare(nu, 20000) / nu)[:, None]
    mu, fitted, _, _ = F.t_em(z, nu)
    assert np.allclose(fitted, psi, atol=0.03) and np.allclose(mu, 0, atol=0.02)


def test_dcc_loglik_is_zero_with_identity_correlation_and_no_dynamics():
    eps = np.random.default_rng(6).standard_normal((50, 3))
    ll, ok = F.dcc_loglik(eps, np.eye(3), 0.0, 0.0)
    assert ok and np.allclose(ll, 0.0)


def test_to_prices_needs_a_stated_start():
    prices = to_prices(np.log([1.1, 0.5]), start=100.0)
    assert np.allclose(prices, [100.0, 110.0, 55.0])
    with pytest.raises(CheckFailure):
        to_prices([0.0], start=None)


def test_stream_helper_is_mc_standard():
    assert np.array_equal(stream(1, "x", 0).standard_normal(3), stream(1, "x", 0).standard_normal(3))
