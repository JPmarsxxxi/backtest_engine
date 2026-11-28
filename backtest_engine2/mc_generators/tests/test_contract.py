"""SPEC acceptance A1-A5 for every generator built so far (the case table grows as modules land)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from mc_standard import CheckFailure, GeneratorCard, check_routine_keeps_stream, stream
from mc_generators import claims
from mc_generators.base import Fitted, sample_paths

from .cases import cases
from .helpers import business_dates, fit_kwargs

CASES = cases()
IDS = [c.name for c in CASES]


@pytest.fixture(scope="module")
def fitted_cases():
    out = {}
    for case in CASES:
        data = case.make_data(stream(77, "contract", 0))
        out[case.name] = (case, data, case.make_spec().fit(data, **fit_kwargs(data.shape[0])))
    return out


def test_every_planned_generator_has_a_case():
    """The claims table lists the planned generators; each must be built and in the case table."""
    assert set(claims.GENERATORS) == set(IDS)


@pytest.mark.parametrize("name", IDS)
def test_a1_signatures_have_no_defaults_for_settings(name):
    case = next(c for c in CASES if c.name == name)
    spec = case.make_spec()
    init = inspect.signature(type(spec).__init__)
    defaulted = [p.name for p in init.parameters.values()
                 if p.name != "self" and p.default is not inspect.Parameter.empty]
    assert not defaulted, f"{name} has defaults for {defaulted}"
    fit = inspect.signature(type(spec).fit)
    assert [p for p in ("dates", "learning_window", "sealed_dates") if p in fit.parameters] == \
        ["dates", "learning_window", "sealed_dates"]
    assert all(fit.parameters[p].default is inspect.Parameter.empty
               for p in ("dates", "learning_window", "sealed_dates"))


@pytest.mark.parametrize("name", IDS)
def test_a1_fitted_has_card_record_and_sample(fitted_cases, name):
    case, data, fitted = fitted_cases[name]
    assert isinstance(fitted, Fitted) and isinstance(fitted.card, GeneratorCard)
    assert fitted.card.measure == "real_world" and fitted.card.name == name
    assert isinstance(fitted.fit_record, dict) and fitted.fit_record
    out = fitted.sample(stream(1, "x", 0), n_steps=40)
    assert out.shape == (40, fitted.n_assets) and np.all(np.isfinite(out))
    assert fitted.n_assets == (1 if data.ndim == 1 else data.shape[1])


@pytest.mark.parametrize("name", IDS)
def test_a2_sample_keeps_the_stream_and_repeats(fitted_cases, name):
    _, _, fitted = fitted_cases[name]
    check_routine_keeps_stream(lambda rng: fitted.sample(rng, n_steps=30))
    first = fitted.sample(stream(5, "y", 3), n_steps=30)
    again = fitted.sample(stream(5, "y", 3), n_steps=30)
    assert np.array_equal(first, again)


@pytest.mark.parametrize("name", IDS)
def test_a2_one_and_four_workers_identical(fitted_cases, name):
    _, _, fitted = fitted_cases[name]
    one = sample_paths(fitted, master_seed=9, namespace="w", n_paths=8, n_steps=25, workers=1)
    four = sample_paths(fitted, master_seed=9, namespace="w", n_paths=8, n_steps=25, workers=4)
    assert np.array_equal(one, four)


@pytest.mark.parametrize("name", IDS)
def test_a3_sealed_and_outside_window_raise(name):
    case = next(c for c in CASES if c.name == name)
    data = case.make_data(stream(77, "contract", 0))
    dates = business_dates(data.shape[0])
    with pytest.raises(CheckFailure) as caught:
        case.make_spec().fit(data, weights=None, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[dates[3]])
    assert caught.value.rule_id == "Q6"
    with pytest.raises(CheckFailure) as caught:
        case.make_spec().fit(data, weights=None, dates=dates, learning_window=[dates[2], dates[-1]], sealed_dates=[])
    assert caught.value.rule_id == "B3"


@pytest.mark.parametrize("name", IDS)
def test_a4_card_text_is_generated_from_the_claims_table(fitted_cases, name):
    _, _, fitted = fitted_cases[name]
    keeps, breaks = claims.card_text(name, fitted.settings)
    assert fitted.card.keeps == keeps and fitted.card.breaks == breaks


@pytest.mark.parametrize("name", IDS)
def test_a5_output_moments_vary_across_seeds(fitted_cases, name):
    """No moment forcing (B4): the sample mean and sd of output differ from stream to stream."""
    _, _, fitted = fitted_cases[name]
    if name == "permutation":
        pytest.skip("a full-length permutation keeps the exact set of values by design; see the shorter path below")
    means = [fitted.sample(stream(3, "m", k), n_steps=60).mean() for k in range(6)]
    sds = [fitted.sample(stream(3, "m", k), n_steps=60).std() for k in range(6)]
    assert np.ptp(means) > 0 and np.ptp(sds) > 0


def test_a5_permutation_shorter_paths_vary(fitted_cases):
    _, _, fitted = fitted_cases["permutation"]
    means = [fitted.sample(stream(3, "m", k), n_steps=60).mean() for k in range(6)]
    assert np.ptp(means) > 0
