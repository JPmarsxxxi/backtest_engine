"""Stage 4c: regime_switch wraps the repo read-only, recovers a known chain, refuses what it cannot fit."""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import stream
from mc_generators.base import FitRefused
from mc_generators.regime import REGIME_REPO, RegimeSwitch

from .helpers import fit_kwargs


def _spec(**over):
    settings = dict(n_states=2, state_law="normal", nu=None, n_starts=4, tolerance=1e-8, max_iter=1000,
                    start_rule="kmeans", start_seed=5, initial_state="stationary", parameter_uncertainty="fixed")
    settings.update(over)
    return RegimeSwitch(**settings)


def _chain(rng, n, stay=(0.99, 0.97), sd=(0.007, 0.02), mu=(5e-4, -8e-4)):
    states = np.zeros(n, dtype=int)
    for t in range(1, n):
        states[t] = states[t - 1] if rng.random() < stay[states[t - 1]] else 1 - states[t - 1]
    return np.take(mu, states) + np.take(sd, states) * rng.standard_normal(n), states


def test_recovers_two_states_and_reports_errors():
    x, _ = _chain(np.random.default_rng(1), 5000)
    fitted = _spec().fit(x, **fit_kwargs(5000))
    rec = fitted.fit_record
    sds = sorted(np.sqrt(rec["var"]))
    assert sds[0] == pytest.approx(0.007, rel=0.1) and sds[1] == pytest.approx(0.02, rel=0.1)
    assert all(p > 0.9 for p in np.diag(rec["G"])) and rec["robust_errors"]["se"] is not None
    assert rec["non_persistent_states"] == []


def test_refuses_multi_asset_and_t_fit():
    with pytest.raises(FitRefused) as caught:
        _spec().fit(np.zeros((100, 2)) + np.random.default_rng(2).standard_normal((100, 2)), **fit_kwargs(100))
    assert caught.value.code == "too_many_assets"
    with pytest.raises(FitRefused) as caught:
        _spec(state_law="student_t", nu=4.0).fit(np.random.default_rng(3).standard_normal(200), **fit_kwargs(200))
    assert caught.value.code == "unsupported"


def test_direct_t_states_and_stationary_start():
    fitted = _spec(state_law="student_t", nu=5.0).direct(mu=[0, 0], sd=[0.01, 0.03],
                                                          transition=[[0.98, 0.02], [0.05, 0.95]], time_step="1 day")
    path, states = fitted.simulate_with_states(stream(1, "r", 0), 200_000)
    share = np.mean(states == 1)
    assert share == pytest.approx(0.02 / 0.07, abs=0.03)


def test_no_bytecode_or_cache_written_into_the_repo():
    _spec().fit(_chain(np.random.default_rng(4), 600)[0], **fit_kwargs(600))
    from mc_generators.known_answers.recovery import _regime_rep  # The repo's simulators, as recovery uses them.
    _regime_rep(2500, stream(1, "guard", 0), 0)
    written = [p for p in REGIME_REPO.rglob("*") if p.name == "__pycache__" or p.suffix in (".pyc", ".nbi", ".nbc")]
    assert written == []


def test_refuses_a_transition_probability_on_its_edge():
    rng = np.random.default_rng(7)  # One switch, never reversed: a stay of 1 is on its edge, so the fit refuses.
    x = np.concatenate([0.007 * rng.standard_normal(400), 0.03 * rng.standard_normal(200)])
    with pytest.raises(FitRefused) as caught:
        _spec().fit(x, **fit_kwargs(600))
    assert caught.value.code == "constraint" and caught.value.found["edges"]
