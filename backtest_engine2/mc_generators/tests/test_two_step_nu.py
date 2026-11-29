"""Acceptance 9b, second /verify: nu fitted on GARCH or DCC residuals gets a two-step error (Engle 2002 eq. 33),
and recovery scores the coverage of DCC's and regime_switch's errors. Made-up data only."""
from __future__ import annotations

import numpy as np

from mc_generators.fitting import two_step_covariance
from mc_generators.known_answers import recovery as R
from mc_generators.known_answers.common import fit, garch_path, spec_for


def test_two_step_covariance_without_first_step_dependence_is_the_sandwich():
    rng = np.random.default_rng(0)
    s1, s2 = rng.standard_normal((400, 3)), rng.standard_normal((400, 2))
    a11 = -np.diag([400.0, 380.0, 410.0])
    a22 = -np.array([[400.0, 20.0], [20.0, 390.0]])
    out = two_step_covariance(s1, a11, s2, np.zeros((2, 3)), a22)
    inv = np.linalg.inv(a22)
    assert np.allclose(out["covariance"], inv @ (s2.T @ s2) @ inv.T)


def test_two_step_covariance_subtracts_the_first_step_part():
    rng = np.random.default_rng(1)
    s1 = rng.standard_normal((500, 1))
    s2 = 0.8 * s1 + 0.2 * rng.standard_normal((500, 1))
    a11, a21, a22 = np.array([[-500.0]]), np.array([[-400.0]]), np.array([[-500.0]])
    corrected = two_step_covariance(s1, a11, s2, a21, a22)["se"][0]
    naive = two_step_covariance(s1, a11, s2, np.zeros((1, 1)), a22)["se"][0]
    assert corrected < naive  # psi = s2 - 0.8 s1 removes most of s2.


def test_garch_with_fitted_t_innovations_reports_a_nu_error():
    y = garch_path(np.random.default_rng(1), 2500, omega=0.05, alpha=0.1, beta=0.85, dof=5)
    asset = fit(spec_for("garch", innovation="student_t", nu_rule="fit"), y).fit_record["assets"][0]
    se = asset["nu_se"]["se"]
    low, high = asset["nu_profile"]["profile_interval_95"]
    assert 0 < se and "eq. 33" in asset["nu_se"]["note"]
    assert 0.25 < 2 * 1.96 * se / (high - low) < 4  # Same scale as the profile interval (grid-coarse).


def test_garch_with_stated_nu_has_no_nu_error():
    y = garch_path(np.random.default_rng(1), 1000, dof=5)
    asset = fit(spec_for("garch", innovation="student_t", nu_rule="fixed", nu=5.0), y).fit_record["assets"][0]
    assert "nu_se" not in asset


def test_dcc_with_fitted_t_innovations_reports_a_nu_error():
    record = fit(spec_for("dcc", innovation="student_t", nu_rule="fit"),
                 R.dcc_true_path(np.random.default_rng(1), 2500, dof=5)).fit_record
    assert record["nu_se"]["se"] > 0 and "stacked" in record["nu_se"]["note"]
    assert abs(record["nu"] - 5) < 4 * record["nu_se"]["se"]


def test_recovery_scores_dcc_and_regime_errors():
    dcc_row = R._dcc_true_rep(1000, None, np.random.default_rng(1), 0)
    assert len(dcc_row) == 8 and set(dcc_row[2:]) <= {0.0, 1.0}
    regime_row = R._regime_rep(2500, np.random.default_rng(1), 0)
    assert len(regime_row) == 13 and all(v in (0.0, 1.0, R.NO_SE) for v in regime_row[7:])


def test_a_fit_without_errors_is_not_a_failed_repetition():
    """A missing SE is a finite marker, so run_repetitions keeps the fit; _cover counts it beside the rate."""
    assert R._covers(0.1, None, 0.1) == R.NO_SE and np.isfinite(R.NO_SE)
    out = R._cover([1.0, 0.0, R.NO_SE, 1.0])
    assert out["n"] == 3 and out["fits_without_se"] == 1
