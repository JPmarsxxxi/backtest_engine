"""A worked pricing example: one European call, by simulation and by formula.

    python -m mc_standard.examples.black_scholes <out_folder>

It proves a pricing estimator plugs in with only a new generator card and the existing
checks, with no change to scoring or reporting. It is not a pricing library. Because a
closed-form answer exists, this is a Tool check on a risk-neutral generator. The checks
refuse that generator in a Luck test or What-if risk.
"""
from __future__ import annotations

import math
import sys
from functools import partial

import numpy as np
from scipy import stats

from ..errors import mean_error
from ..gate import gate_rate
from ..generator_card import GeneratorCard
from ..plan import RunGuard, RunPlan
from ..results import Report, render_text
from ..rng import pilot_then_fixed, run_repetitions

S0, STRIKE, RATE, SIGMA, MATURITY = 50.0, 50.0, 0.05, 0.30, 1.0
DRAWS_PER_PRICE = 10_000
CONFIDENCE = 0.99

CARD = GeneratorCard(
    name="exact_risk_neutral_lognormal", measure="risk_neutral", time_step="one step to maturity",
    discretization="exact solution of geometric Brownian motion", keeps="the Black-Scholes law at maturity",
    breaks="everything a real market does beyond that law", known_bias="none: the terminal law is exact",
    learning_window=None)


def closed_form() -> float:
    """The Black-Scholes call value."""
    d1 = (math.log(S0 / STRIKE) + (RATE + SIGMA**2 / 2) * MATURITY) / (SIGMA * math.sqrt(MATURITY))
    d2 = d1 - SIGMA * math.sqrt(MATURITY)
    return S0 * stats.norm.cdf(d1) - STRIKE * math.exp(-RATE * MATURITY) * stats.norm.cdf(d2)


def _payoffs(rng: np.random.Generator, count: int) -> np.ndarray:
    z = rng.standard_normal(count)
    terminal = S0 * np.exp((RATE - SIGMA**2 / 2) * MATURITY + SIGMA * math.sqrt(MATURITY) * z)
    return math.exp(-RATE * MATURITY) * np.maximum(terminal - STRIKE, 0.0)


def discounted_payoff(rng: np.random.Generator, k: int) -> float:
    """One repetition: the discounted payoff on one exact risk-neutral path."""
    return float(_payoffs(rng, 1)[0])


def covers_closed_form(truth: float, confidence: float, rng: np.random.Generator, k: int) -> float:
    """One whole pricing run: does its interval contain the formula's value?"""
    estimate = mean_error(_payoffs(rng, DRAWS_PER_PRICE), sampling="plain", confidence=confidence)
    return float(estimate.lower <= truth <= estimate.upper)


def make_plan(*, master_seed: int) -> RunPlan:
    return RunPlan(
        check_type="tool_check", plain_question="Does simulation recover the known call value?",
        randomised="the terminal stock price, under the risk-neutral law", kept="S0, strike, rate, volatility, maturity",
        estimand="the discounted expected payoff of one European call",
        run_count={"mode": "pilot_fixed", "pilot_size": 1000, "target_error": 0.05},
        max_failed_share=0.0, master_seed=master_seed, generator_card=CARD, learning_window=None,
        sealed_dates=[], uses_blocks=False, chunk_length=None, comparison_lengths=None, realism_limits=None,
        stretch_length=None, uses_opened_test_data=False, price_free=False, actor="human")


def price(*, master_seed: int, workers: int, out_dir=None) -> dict:
    """Price the call through the shared checks, and save the result if a folder is given."""
    plan = make_plan(master_seed=master_seed)
    guard = RunGuard(plan, [], out_dir=out_dir)
    with guard:
        result = pilot_then_fixed(discounted_payoff, master_seed=master_seed,
                                  pilot_size=plan.run_count["pilot_size"],
                                  target_error=plan.run_count["target_error"], confidence=CONFIDENCE,
                                  workers=workers, max_failed_share=plan.max_failed_share, guard=guard)
        report = Report(plan, guard, title="European call against its formula")
        report.record_run(result.pilot)
        report.record_run(result.final)
        report.add_number("simulated call value", result.estimate)
        path = report.save(out_dir) if out_dir is not None else None
    return {"estimate": result.estimate, "truth": closed_form(), "report": report.finish(), "path": path}


def coverage_gate(*, master_seed: int, workers: int, runs: int, confidence: float):
    """Interval coverage over repeated pricing runs, scored by the shared gate."""
    fn = partial(covers_closed_form, closed_form(), confidence)
    run = run_repetitions(fn, master_seed=master_seed, namespace="pricing_coverage", count=runs,
                          workers=workers, max_failed_share=0.0, guard=None)
    return gate_rate(int(np.sum(run.values)), run.completed, measure="coverage", nominal=confidence)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    outcome = price(master_seed=20261109, workers=1, out_dir=argv[0])
    print(render_text(outcome["report"]), end="")
    print(f"Closed form: {outcome['truth']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
