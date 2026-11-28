"""Besag & Clifford (1991) sequential p-value: stated numbers, exact null distribution, stop reasons."""
import math

import numpy as np
import pytest
from scipy import stats

from mc_standard import (CAP_REACHED, STOPPED_AT_H, CheckFailure, RepetitionFailed, sequential_expected_draws,
                         sequential_pvalue, sequential_support, stream)


def _uniform(rng):
    return rng.random()


def test_expected_draws_match_the_paper():
    # Section 2: "With n = 1000 the expected sample size is 97.7 when h = 20 and 55.5 when h = 10 under H0."
    assert round(sequential_expected_draws(10, 999), 1) == 55.6  # 55.555..., printed 55.5 (truncated) in the paper
    assert math.floor(sequential_expected_draws(10, 999) * 10) / 10 == 55.5
    assert round(sequential_expected_draws(20, 999), 1) == 97.7


def test_null_distribution_is_exact_on_the_support():
    """Under the null (observed and draws from the same continuous law), pr(P <= a) = a at every support point."""
    h, cap, reps = 3, 39, 20000
    support = sequential_support(h, cap)
    values, draws = np.empty(reps), np.empty(reps)
    for r in range(reps):
        observed = stream(11, "test/observed", r).random()
        est = sequential_pvalue(_uniform, observed, h=h, max_draws=cap,
                                rng_stream=lambda k, r=r: stream(11, f"test/null/{r}", k))
        values[r], draws[r] = est.value, est.n
    assert set(np.round(values, 12)) <= set(np.round(support, 12))
    for a in support:
        hits = int(np.sum(values <= a + 1e-12))
        lo, hi = stats.binomtest(hits, reps).proportion_ci(0.999, method="exact")
        assert lo <= a <= hi, (a, hits / reps)
    # The mean number of draws agrees with the stated formula (SE from the sample).
    se = draws.std(ddof=1) / math.sqrt(reps)
    assert abs(draws.mean() - sequential_expected_draws(h, cap)) < 4 * se


def test_known_p_value_is_estimated():
    """Observed fixed at the 0.98 quantile of a uniform null: true p = 0.02. h/L is the open-scheme estimate; L - h
    is negative binomial, so its exact mean is computed and compared (h/L sits slightly above p, by about h/(h-1):
    "the estimates are substantially the same when l is large"). Its SE is about p/sqrt(h)."""
    h, reps, ests = 10, 400, []
    for r in range(reps):
        est = sequential_pvalue(_uniform, 0.98, h=h, max_draws=10_000,
                                rng_stream=lambda k, r=r: stream(5, f"test/known/{r}", k))
        assert STOPPED_AT_H in est.method
        ests.append(est.value)
    ests = np.array(ests)
    y = np.arange(0, 20000)
    exact_mean = float(np.sum(h / (h + y) * stats.nbinom.pmf(y, h, 0.02)))
    assert abs(ests.mean() - exact_mean) < 4 * ests.std(ddof=1) / math.sqrt(reps)
    assert 0.6 < ests.std(ddof=1) / (0.02 / math.sqrt(h)) < 1.5


def test_cap_reached_reports_draws_and_reason():
    """Edge case 7 (selection SPEC): the cap stops the run; p = (g+1)/(cap+1) with draws and 'cap reached'."""
    est = sequential_pvalue(_uniform, 0.999, h=10, max_draws=99, rng_stream=lambda k: stream(3, "test/cap", k))
    assert CAP_REACHED in est.method and est.n == 99
    g = sum(stream(3, "test/cap", k).random() >= 0.999 for k in range(99))
    assert est.value == pytest.approx((g + 1) / 100)


def test_stops_at_h_with_h_over_l():
    est = sequential_pvalue(_uniform, 0.0, h=10, max_draws=999, rng_stream=lambda k: stream(3, "test/h", k))
    assert est.n == 10 and est.value == 1.0 and STOPPED_AT_H in est.method


def test_ties_count_as_at_least_observed():
    est = sequential_pvalue(lambda rng: 1.0, 1.0, h=4, max_draws=50, rng_stream=lambda k: stream(1, "t", k))
    assert est.value == 1.0 and est.n == 4


def test_replayable_and_failed_draws_counted():
    def flaky(rng):
        u = rng.random()
        if u < 0.1:
            raise RepetitionFailed("E8", "planted failure", u, "a draw")
        return u
    a = sequential_pvalue(flaky, 0.9, h=10, max_draws=500, rng_stream=lambda k: stream(9, "test/flaky", k))
    b = sequential_pvalue(flaky, 0.9, h=10, max_draws=500, rng_stream=lambda k: stream(9, "test/flaky", k))
    assert a.to_dict() == b.to_dict()
    assert "failed draws kept out" in a.method


@pytest.mark.parametrize("kwargs", [dict(h=0, max_draws=10), dict(h=5, max_draws=4), dict(h=2.5, max_draws=10)])
def test_bad_settings_refused(kwargs):
    with pytest.raises(CheckFailure):
        sequential_pvalue(_uniform, 0.5, rng_stream=lambda k: stream(1, "t", k), **kwargs)


def test_non_finite_observed_refused():
    with pytest.raises(CheckFailure):
        sequential_pvalue(_uniform, float("nan"), h=2, max_draws=10, rng_stream=lambda k: stream(1, "t", k))
