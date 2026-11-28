"""S10 weighted fits (selection/SPEC.md acceptance 7 and edge case 15).

For every generator: (a) all weights equal gives the unweighted fit to 1e-10; (b) on made-up data from a
known model whose parameter changes halfway, exponential weights (Nystrup et al. 2018 eqs. 3-4) track the
new value better than the unweighted fit. Plus the weight checks and the resamplers that refuse weights.
"""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import stream

from mc_generators.base import FitRefused, check_weights, draw_rows, exponential_weights, row_probabilities
from mc_generators.dcc import Dcc
from mc_generators.fitting import regime_step_loglik
from mc_generators.garch import Garch
from mc_generators.gaussian import Gbm
from mc_generators.heavy import StudentT
from mc_generators.jumps import MertonJump
from mc_generators.known_answers.common import press, regime_chain
from mc_generators.panels import PanelDateBlocks, PanelStockResample, PanelTwoWay
from mc_generators.regime import RegimeSwitch, _per_step_loglik
from mc_generators.resample import BlockBootstrap, IidResample, Permutation

from .helpers import correlated_garch, fit_kwargs, garch_series


def kw(n: int, weights) -> dict:
    return dict(fit_kwargs(n), weights=weights)


def _numbers(value, path=""):
    """Flatten a fit record into (path, float) pairs, skipping text and the weights report."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("weights", "method", "weighted_search", "note", "se_note", "mu_se_note", "scale_se_note"):
                continue
            yield from _numbers(item, f"{path}/{key}")
    elif isinstance(value, (list, tuple, np.ndarray)) and not isinstance(value, str):
        for i, item in enumerate(value):
            yield from _numbers(item, f"{path}[{i}]")
    elif isinstance(value, (bool, np.bool_)) or value is None or isinstance(value, str):
        return
    elif isinstance(value, (int, float, np.integer, np.floating)):
        yield path, float(value)


def assert_same_record(a: dict, b: dict, tol: float = 1e-10) -> None:
    left, right = dict(_numbers(a)), dict(_numbers(b))
    assert left.keys() == right.keys()
    for key in left:
        x, y = left[key], right[key]
        if np.isnan(x) and np.isnan(y):
            continue
        assert abs(x - y) <= tol * max(1.0, abs(x), abs(y)), (key, x, y)


GARCH = dict(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None, start="unconditional",
             burn_in=0, parameter_uncertainty="fixed")


def _regime():
    return RegimeSwitch(n_states=2, state_law="normal", nu=None, n_starts=5, tolerance=1e-8, max_iter=2000,
                        start_rule="kmeans", start_seed=1, initial_state="stationary", parameter_uncertainty="fixed")


# ------------------------------------------------------------------------------------------ the weights
def test_exponential_weights_follow_nystrup():
    w = exponential_weights(5000, 250.0)
    assert w[-1] == 1.0 and w[-2] == pytest.approx(1 - 1 / 250)
    assert w.sum() / w.max() == pytest.approx(250.0, rel=1e-6)  # N_e = 1 / (1 - f) (eq. 4).
    with pytest.raises(FitRefused) as refused:
        exponential_weights(10, 1.0)
    assert refused.value.code == "bad_setting"


@pytest.mark.parametrize("weights,code", [(np.ones(9), "input_shape"), (np.r_[np.ones(9), 0.0], "bad_setting"),
                                          (np.r_[np.ones(9), np.nan], "bad_setting"),
                                          (np.r_[np.ones(9), -1.0], "bad_setting")])
def test_bad_weights_are_refused(weights, code):
    with pytest.raises(FitRefused) as refused:
        check_weights(weights, 10)
    assert refused.value.code == code


def test_weights_argument_is_required():
    no_weights = {k: v for k, v in fit_kwargs(10).items() if k != "weights"}
    with pytest.raises(TypeError):
        Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(np.zeros((10, 1)), **no_weights)


def test_effective_sample_is_reported():
    y = np.random.default_rng(0).standard_normal((800, 1)) * 0.01
    record = Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(
        y, **kw(800, exponential_weights(800, 100.0))).fit_record["weights"]
    assert record["given"] and record["effective_rows"] == pytest.approx(100.0, rel=1e-3)
    assert 0 < record["kish_effective_rows"] < 800
    assert Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(
        y, **kw(800, None)).fit_record["weights"]["given"] is False


def test_weighted_draws_follow_the_probabilities():
    p = np.array([0.1, 0.2, 0.7])
    rows = draw_rows(stream(3, "w", 0), 3, 200_000, p)
    assert np.bincount(rows, minlength=3) / rows.size == pytest.approx(p, abs=0.005)
    assert row_probabilities(np.full(5, 2.0)) is None


# ------------------------------------------------------------------------------------------ equal weights (E15)
def _equal_cases():
    rng = np.random.default_rng(42)
    two = correlated_garch(rng, 1500, rho=0.3 + 0.3 * np.sin(2 * np.pi * np.arange(1500) / 200))
    return [
        ("gbm", lambda: Gbm(parameter_uncertainty="fixed", singular_covariance="refuse"),
         rng.standard_normal((400, 3)) * 0.01, 2.5),
        ("student_t", lambda: StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed"),
         rng.standard_t(5, (1500, 2)) * 0.01, 1.0),
        ("merton_jump", lambda: MertonJump(jump_dependence="independent", drift_form="log_drift",
                                           parameter_uncertainty="fixed", singular_covariance="refuse"),
         press(np.random.default_rng(7), 4000), 2.5),
        ("garch", lambda: Garch(**GARCH), garch_series(rng, 1500), 1.0),
        ("garch_t_ar1", lambda: Garch(**dict(GARCH, mean="ar1", innovation="student_t", nu_rule="fit")),
         garch_series(rng, 1500, dof=6), 1.0),
        ("garch_resampled_gjr", lambda: Garch(**dict(GARCH, asymmetry="negative", innovation="resampled")),
         garch_series(rng, 1500), 1.0),
        ("dcc", lambda: Dcc(**GARCH), two, 1.0),
        ("regime_switch", _regime, regime_chain(np.random.default_rng(9), 1500)[0], 1.0),
        ("iid_resample", IidResample, rng.standard_normal((50, 2)), 3.0),
        ("permutation", Permutation, rng.standard_normal((50, 2)), 3.0),
        ("block_bootstrap", lambda: BlockBootstrap(method="stationary", block_length=5),
         rng.standard_normal((80, 2)), 3.0),
        ("panel_date_blocks", lambda: PanelDateBlocks(method="moving", block_length=5),
         rng.standard_normal((80, 6)), 3.0),
        ("panel_stock_resample", PanelStockResample, rng.standard_normal((60, 6)), 3.0),
        ("panel_two_way", PanelTwoWay, rng.standard_normal((60, 6)), 3.0),
    ]


@pytest.mark.parametrize("name,make,data,level", _equal_cases(), ids=[c[0] for c in _equal_cases()])
def test_equal_weights_give_the_unweighted_fit(name, make, data, level):
    n = np.asarray(data).shape[0]
    plain = make().fit(data, **kw(n, None))
    equal = make().fit(data, **kw(n, np.full(n, level)))
    assert_same_record(plain.fit_record, equal.fit_record)
    a = plain.sample(stream(11, "eq", 0), n_steps=40)
    b = equal.sample(stream(11, "eq", 0), n_steps=40)
    assert np.allclose(a, b, rtol=1e-10, atol=1e-14)


# ------------------------------------------------------------------------------------------ tracking a change
def _tracks(old, new, plain, weighted):
    """The weighted estimate is nearer the value after the change than the unweighted one."""
    assert abs(weighted - new) < abs(plain - new), (old, new, plain, weighted)


def test_gbm_tracks_a_volatility_change():
    rng = np.random.default_rng(1)
    y = np.concatenate([0.01 * rng.standard_normal(1500), 0.02 * rng.standard_normal(1500)]).reshape(-1, 1)
    spec = Gbm(parameter_uncertainty="fixed", singular_covariance="refuse")
    sd = lambda w: np.sqrt(spec.fit(y, **kw(3000, w)).fit_record["covariance"][0][0])
    _tracks(0.01, 0.02, sd(None), sd(exponential_weights(3000, 250)))


def test_student_t_tracks_a_scale_change():
    rng = np.random.default_rng(2)
    y = np.concatenate([0.01 * rng.standard_t(5, 2000), 0.02 * rng.standard_t(5, 2000)]).reshape(-1, 1)
    spec = StudentT(nu_rule="fixed", nu=5.0, parameter_uncertainty="fixed")
    sd = lambda w: np.sqrt(spec.fit(y, **kw(4000, w)).fit_record["covariance"][0][0])
    _tracks(0.01 * np.sqrt(5 / 3), 0.02 * np.sqrt(5 / 3), sd(None), sd(exponential_weights(4000, 300)))


def test_merton_tracks_a_jump_rate_change():
    rng = np.random.default_rng(3)
    y = np.concatenate([press(rng, 6000, lam=0.1), press(rng, 6000, lam=0.4)])
    spec = MertonJump(jump_dependence="independent", drift_form="log_drift", parameter_uncertainty="fixed",
                      singular_covariance="refuse")
    lam = lambda w: spec.fit(y, **kw(12000, w)).fit_record["jump_rate_lambda"][0]
    _tracks(0.1, 0.4, lam(None), lam(exponential_weights(12000, 1500)))


def test_garch_tracks_an_omega_change():
    rng = np.random.default_rng(4)
    y = np.concatenate([garch_series(rng, 3000, omega=0.05), garch_series(rng, 3000, omega=0.2)])
    spec = Garch(**GARCH)
    omega = lambda w: spec.fit(y, **kw(6000, w)).fit_record["assets"][0]["omega"]
    _tracks(0.05, 0.2, omega(None), omega(exponential_weights(6000, 1000)))


def test_dcc_tracks_a_correlation_change():
    rng = np.random.default_rng(5)
    t = np.arange(3000)  # Correlation moves around its level (so a and b are interior), and the level jumps.
    y = correlated_garch(rng, 3000, rho=np.where(t < 1500, 0.1, 0.6) + 0.25 * np.sin(2 * np.pi * t / 200))
    spec = Dcc(**GARCH)
    rho = lambda w: spec.fit(y, **kw(3000, w)).fit_record["S"][0][1]
    _tracks(0.1, 0.6, rho(None), rho(exponential_weights(3000, 300)))


def test_weighted_correlation_with_equal_weights_is_the_sample_correlation():
    from mc_generators.dcc import weighted_correlation
    x = np.random.default_rng(3).standard_normal((300, 3))
    assert np.allclose(weighted_correlation(x, np.full(300, 2.0)), np.corrcoef(x, rowvar=False), rtol=0, atol=1e-12)


def test_regime_tracks_a_state_volatility_change():
    rng = np.random.default_rng(6)
    first, _ = regime_chain(rng, 1200, sd=(0.007, 0.02))
    second, _ = regime_chain(rng, 1200, sd=(0.007, 0.04))
    y = np.concatenate([first, second])
    high = lambda w: float(np.sqrt(max(_regime().fit(y, **kw(2400, w)).fit_record["var"])))
    _tracks(0.02, 0.04, high(None), high(exponential_weights(2400, 250)))


def test_regime_kernel_matches_the_reference_filter():
    x = regime_chain(np.random.default_rng(8), 500)[0]
    args = (np.array([0.0, 1e-3]), np.array([5e-5, 4e-4]), np.array([[0.97, 0.03], [0.06, 0.94]]),
            np.array([0.6, 0.4]))
    for a, b in zip(_per_step_loglik(x, *args), regime_step_loglik(x, *args)):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("make", [IidResample, lambda: BlockBootstrap(method="circular", block_length=10),
                                  lambda: PanelDateBlocks(method="stationary", block_length=10)],
                         ids=["iid_resample", "block_bootstrap", "panel_date_blocks"])
def test_resamplers_track_a_volatility_change(make):
    rng = np.random.default_rng(7)
    y = np.concatenate([0.01 * rng.standard_normal((1000, 2)), 0.02 * rng.standard_normal((1000, 2))])
    spec = make()
    sd = lambda w: float(np.concatenate([spec.fit(y, **kw(2000, w)).sample(stream(1, "t", k), n_steps=500)
                                         for k in range(20)]).std())
    _tracks(0.01, 0.02, sd(None), sd(exponential_weights(2000, 200)))


def test_two_way_tracks_a_date_effect_change():
    rng = np.random.default_rng(8)
    dates = np.concatenate([0.01 * rng.standard_normal(600), 0.03 * rng.standard_normal(600)])
    y = dates[:, None] + 0.01 * rng.standard_normal((1200, 5))
    spec = PanelTwoWay()
    sd = lambda w: float(np.concatenate([spec.fit(y, **kw(1200, w)).sample(stream(2, "t", k), n_steps=300)
                                         for k in range(20)]).mean(axis=1).std())
    _tracks(0.01, 0.03, sd(None), sd(exponential_weights(1200, 100)))


def test_permutation_tracks_a_volatility_change():
    """Weighted draws without replacement favour recent rows, so a path shorter than the data follows the change."""
    rng = np.random.default_rng(9)
    y = np.concatenate([0.01 * rng.standard_normal((1000, 2)), 0.02 * rng.standard_normal((1000, 2))])
    spec = Permutation()
    sd = lambda w: float(np.concatenate([spec.fit(y, **kw(2000, w)).sample(stream(3, "t", k), n_steps=200)
                                         for k in range(20)]).std())
    _tracks(0.01, 0.02, sd(None), sd(exponential_weights(2000, 200)))


def test_weighted_permutation_never_repeats_a_row_and_a_full_path_uses_every_row():
    rng = np.random.default_rng(10)
    y = np.arange(300.0).reshape(-1, 1)
    fitted = Permutation().fit(y, **kw(300, exponential_weights(300, 20)))
    part = fitted.sample(stream(4, "t", 0), n_steps=250)[:, 0]  # Most rows have tiny weights: the
    assert len(set(part)) == part.size                                     # fallback finishes the draw.
    full = fitted.sample(stream(4, "t", 1), n_steps=300)[:, 0]
    assert sorted(full) == list(range(300))


def test_weighted_draw_without_replacement_matches_the_sequential_rule():
    """First and second draws follow p_i and sum_j p_j p_i / (1 - p_j) (sequential draws without replacement)."""
    from mc_generators.resample import draw_without_replacement
    p = np.array([0.5, 0.3, 0.15, 0.05])
    draws = np.array([draw_without_replacement(stream(5, "t", k), p, 2) for k in range(20000)])
    second = np.array([sum(p[j] * p[i] / (1 - p[j]) for j in range(4) if j != i) for i in range(4)])
    assert np.allclose(np.bincount(draws[:, 0], minlength=4) / 20000, p, atol=0.012)
    assert np.allclose(np.bincount(draws[:, 1], minlength=4) / 20000, second, atol=0.012)


def test_stock_resample_tracks_a_volatility_change():
    """With weights, the stretch of dates starts in proportion to the start date's weight: recent stretches."""
    rng = np.random.default_rng(11)
    y = np.concatenate([0.01 * rng.standard_normal((600, 8)), 0.03 * rng.standard_normal((600, 8))])
    spec = PanelStockResample()
    sd = lambda w: float(np.concatenate([spec.fit(y, **kw(1200, w)).sample(stream(6, "t", k), n_steps=200)
                                         for k in range(20)]).std())
    _tracks(0.01, 0.03, sd(None), sd(exponential_weights(1200, 100)))
