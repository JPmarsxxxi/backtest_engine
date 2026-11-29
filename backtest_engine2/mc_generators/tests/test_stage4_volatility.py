"""Stage 4: garch and dcc fits, refusals, starts, burn-in check, two-step errors."""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import stream
from mc_generators.base import FitRefused
from mc_generators.dcc import Dcc
from mc_generators.garch import Garch

from .helpers import correlated_garch, fit_kwargs, garch_series


def _garch(**over):
    settings = dict(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None,
                    start="unconditional", burn_in=500, parameter_uncertainty="fixed")
    settings.update(over)
    return Garch(**settings)


def test_garch_recovers_parameters_with_robust_errors():
    y = garch_series(np.random.default_rng(1), 5000, omega=0.05, alpha=0.1, beta=0.85)
    fitted = _garch().fit(y, **fit_kwargs(5000))
    asset = fitted.fit_record["assets"][0]
    for name, truth in (("alpha", 0.1), ("beta", 0.85)):
        assert abs(asset[name] - truth) < 4 * asset["se_robust"]["a_free" if name == "alpha" else name]
    assert asset["fourth_moment_finite"] and asset["bollerslev_theorem2"] < 1


def test_garch_refuses_white_noise_on_a_bound():
    y = np.random.default_rng(2).standard_normal(1500)
    with pytest.raises(FitRefused) as caught:
        _garch().fit(y, **fit_kwargs(1500))
    assert caught.value.code in ("constraint", "no_convergence")


def _gjr(rng, n, omega, alpha, gamma, beta, negative_indicator):
    z = rng.standard_normal(n + 500)
    h, out = omega / (1 - alpha - gamma / 2 - beta), np.empty(n + 500)
    for t in range(n + 500):
        out[t] = np.sqrt(h) * z[t]
        ind = out[t] < 0 if negative_indicator else out[t] > 0
        h = max(omega + (alpha + gamma * ind) * out[t] ** 2 + beta * h, 1e-12)
    return out[500:]


def test_gjr_sign_conventions_mirror_each_other():
    y = _gjr(np.random.default_rng(3), 6000, 0.05, 0.03, 0.12, 0.85, negative_indicator=True)
    neg = _garch(asymmetry="negative").fit(y, **fit_kwargs(6000)).fit_record["assets"][0]
    pos = _garch(asymmetry="positive").fit(y, **fit_kwargs(6000)).fit_record["assets"][0]
    assert abs(neg["gamma"] - 0.12) < 0.05
    assert abs(pos["gamma"] + neg["gamma"]) < 0.02 and abs(pos["alpha"] - (neg["alpha"] + neg["gamma"])) < 0.02


def test_gjr_refused_when_variance_could_go_negative():
    """GJR's own monthly sign: good news lowers variance, alpha + gamma < 0 (V4). Refused, naming coefficients."""
    y = _gjr(np.random.default_rng(13), 6000, 0.05, 0.10, -0.15, 0.85, negative_indicator=False)
    with pytest.raises(FitRefused) as caught:
        _garch(asymmetry="positive").fit(y, **fit_kwargs(6000))
    assert caught.value.code == "constraint" and "a_ind" in str(caught.value.found)


def test_student_t_innovations_get_nu_and_resampled_keeps_rows():
    y = garch_series(np.random.default_rng(4), 4000, dof=5, assets=2)
    t_fit = _garch(innovation="student_t", nu_rule="fit").fit(y, **fit_kwargs(4000))
    assert 3.5 < t_fit.fit_record["assets"][0]["nu"] < 8
    res = _garch(innovation="resampled").fit(y, **fit_kwargs(4000))
    assert res.params["residuals"].shape == (4000, 2)


def test_start_last_fitted_and_burn_in_share_on_card():
    y = garch_series(np.random.default_rng(5), 2000)
    fitted = _garch(start="last_fitted", burn_in=0).fit(y, **fit_kwargs(2000))
    assert "last fitted state" in fitted.card.discretization and "up to 1" in fitted.card.discretization
    first = fitted.sample(stream(1, "s", 0), n_steps=1)
    assert np.isfinite(first).all()


def test_burn_in_check_goes_on_the_card():
    y = garch_series(np.random.default_rng(6), 2000)
    fitted = _garch(burn_in=300).fit(y, **fit_kwargs(2000))
    checked = fitted.with_burn_in_check(master_seed=3, n_paths=30, n_steps=100)
    assert "Burn-in doubling check" in checked.card.known_bias
    assert "change_when_doubled" in checked.fit_record["burn_in_check"]
    assert "Burn-in doubling check" not in fitted.card.known_bias


def test_garch_direct_refuses_bad_parameters():
    with pytest.raises(FitRefused):
        _garch().direct(c=0, phi=0, omega=1e-6, alpha=0.1, gamma=0, beta=0.95, time_step="1 day")
    fitted = _garch(burn_in=1000).direct(c=0, phi=0, omega=1e-6, alpha=0.05, gamma=0, beta=0.9, time_step="1 day")
    out = fitted.sample(stream(2, "d", 0), n_steps=50)
    assert out.shape == (50, 1)


def _dcc(**over):
    settings = dict(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None,
                    start="unconditional", burn_in=300, parameter_uncertainty="fixed")
    settings.update(over)
    return Dcc(**settings)


def test_dcc_fits_with_two_step_errors_and_refuses_one_asset():
    y = correlated_garch(np.random.default_rng(7), 1000, 0.5 + 0.4 * np.cos(2 * np.pi * np.arange(1000) / 200))
    fitted = _dcc().fit(y, **fit_kwargs(1000))
    rec = fitted.fit_record
    assert 0 < rec["a"] and rec["a"] + rec["b"] < 1
    assert rec["two_step_errors"]["se"]["a"] > 0
    with pytest.raises(FitRefused) as caught:
        _dcc().fit(y[:, :1], **fit_kwargs(1000))
    assert caught.value.code == "too_few_assets"


def test_dcc_refuses_too_few_dates_for_s():
    y = np.random.default_rng(8).standard_normal((40, 60))
    with pytest.raises(FitRefused) as caught:
        _dcc().fit(y, **fit_kwargs(40))
    assert caught.value.code in ("not_positive_definite", "constraint", "no_convergence")
