"""Shared made-up plans and repetition functions. Top-level so worker processes can import them."""
from __future__ import annotations

import numpy as np

from mc_standard import GeneratorCard, RunPlan
from mc_standard.failures import RepetitionFailed


def card(**changes) -> GeneratorCard:
    fields = dict(name="made_up_iid_normal", measure="real_world", time_step="1 day",
                  discretization="exact", keeps="the average and the spread",
                  breaks="all time dependence", known_bias="none known", learning_window=None)
    fields.update(changes)
    return GeneratorCard(**fields)


def plan_fields(**changes) -> dict:
    fields = dict(
        check_type="tool_check", plain_question="Does the tool find a known average?",
        randomised="the made-up data", kept="nothing", estimand="the average of made-up values",
        run_count={"mode": "pilot_fixed", "pilot_size": 50, "target_error": 0.01},
        max_failed_share=0.01, master_seed=20261109, generator_card=None, learning_window=None,
        sealed_dates=[], uses_blocks=False, chunk_length=None, comparison_lengths=None,
        realism_limits=None, stretch_length=None, uses_opened_test_data=False, price_free=False,
        actor="human")
    fields.update(changes)
    return fields


def make_plan(**changes) -> RunPlan:
    return RunPlan(**plan_fields(**changes))


def luck_fields(**changes) -> dict:
    fields = dict(check_type="luck_test", generator_card=card(),
                  realism_limits={"abs_return_autocorr_lag1": [-0.1, 0.5]}, stretch_length=250)
    fields.update(changes)
    return plan_fields(**fields)


def stability_fields(**changes) -> dict:
    fields = dict(check_type="stability_check", uses_blocks=True, chunk_length=10,
                  comparison_lengths=[5, 20])
    fields.update(changes)
    return plan_fields(**fields)


def normal_rep(rng, k):
    """One made-up repetition: the average of ten standard normal draws."""
    return float(rng.standard_normal(10).mean())


def two_outputs_rep(rng, k):
    draws = rng.standard_normal(10)
    return [float(draws.mean()), float(draws.std())]


def failing_rep(rng, k):
    """Every fifth repetition is NaN, and every seventh has a near-zero denominator."""
    value = float(rng.standard_normal())
    if k % 5 == 0:
        return float("nan")
    if k % 7 == 0:
        raise RepetitionFailed("F3", "Ratio denominator near zero.", 1e-12, "above 1e-6")
    return value


def rare_failing_rep(rng, k):
    if k == 3:
        raise ValueError("made-up crash")
    return float(rng.standard_normal())


def reseeding_routine(rng):
    fresh = np.random.default_rng(1)
    rng.bit_generator.state = fresh.bit_generator.state
    return rng.standard_normal(3)


def good_routine(rng):
    return rng.standard_normal(3)


def global_seeding_routine(rng):
    np.random.seed(3)
    return rng.standard_normal(3)


def ar1(rng, phi: float, n: int, burn: int = 500) -> np.ndarray:
    noise = rng.standard_normal(n + burn)
    x = np.empty(n + burn)
    x[0] = noise[0]
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + noise[t]
    return x[burn:]
