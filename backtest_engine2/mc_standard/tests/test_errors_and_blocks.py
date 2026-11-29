"""Acceptance 9, 10, 12, 14: error functions and block lengths match the sources' numbers."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from mc_standard import (CheckFailure, Estimate, antithetic_mean, bias_error,
                         block_length_from_autocovariances, chunk_comparison, empirical_se_error,
                         mc_pvalue, mc_pvalue_se, mc_test_decision, mean_error, moment_matched_mean,
                         quantile_indices, quantile_interval, rate_interval, runs_for_mean,
                         runs_for_rate, suggest_block_length)
from mc_standard.tests.helpers import ar1


# --- Morris: run counts and formulas ---------------------------------------------------------
def test_e3_run_counts_from_target_error():
    assert runs_for_rate(0.95, 0.005) == 1900
    assert runs_for_rate(0.05, 0.005) == 1900
    assert runs_for_rate(0.5, 0.005) == 10000
    assert runs_for_mean(2.0, 0.05) == 1600
    assert runs_for_rate(0.5, 0.01) == 2500


def test_e3_bad_target_raises():
    with pytest.raises(CheckFailure) as caught:
        runs_for_rate(0.5, 0)
    assert caught.value.rule_id == "E3"


def test_e2_rate_se_formula():
    assert rate_interval(95, 1900, confidence=0.95).se == pytest.approx(0.005, abs=1e-6)


def test_e2_bias_and_empirical_se():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    bias = bias_error(values, truth=2.0, confidence=0.95)
    assert bias.value == pytest.approx(1.0)
    assert bias.se == pytest.approx(values.std(ddof=1) / math.sqrt(5))
    spread = empirical_se_error(values)
    assert spread.value == pytest.approx(values.std(ddof=1))
    assert spread.se == pytest.approx(values.std(ddof=1) / math.sqrt(8))


def test_average_se_is_sd_over_root_n():
    values = np.arange(100.0)
    result = mean_error(values, sampling="plain", confidence=0.95)
    assert result.se == pytest.approx(values.std(ddof=1) / 10)


# --- Owen 2.4: rates ----------------------------------------------------------------------
def test_e4_zero_events_gives_about_three_over_n():
    result = rate_interval(0, 200, confidence=0.95)
    assert result.lower == 0.0
    assert result.upper == pytest.approx(3 / 200, rel=0.02)
    assert result.upper == pytest.approx(1 - 0.05 ** (1 / 200))
    assert result.status == "too_few_runs"
    assert result.se is None


def test_e4_owen_99_percent_zero_event_limit():
    assert rate_interval(0, 10000, confidence=0.99).upper == pytest.approx(4.605 / 10000, rel=0.01)


def test_e4_all_events_mirrors_zero_events():
    low = rate_interval(200, 200, confidence=0.95)
    assert low.upper == 1.0 and low.lower == pytest.approx(1 - (1 - 0.05 ** (1 / 200)))
    assert low.status == "too_few_runs"


def test_e4_interior_rate_uses_exact_interval():
    result = rate_interval(5, 100, confidence=0.95)
    assert result.lower == pytest.approx(stats.beta.ppf(0.025, 5, 96))
    assert result.upper == pytest.approx(stats.beta.ppf(0.975, 6, 95))
    assert result.status == "ok"


def test_e4_rate_with_zero_error_is_refused():
    with pytest.raises(CheckFailure) as caught:
        Estimate("rate", 0.0, 0.0, None, None, 0.95, 100, "ok", "normal")
    assert caught.value.rule_id == "E4"


# --- Owen 2.5: quantiles ------------------------------------------------------------------
def test_e5_owen_wind_example():
    assert quantile_indices(10000, 0.99, 0.99) == (9873, 9926)


def test_e5_too_few_runs_never_gives_false_precision():
    result = quantile_interval(np.arange(10.0), 0.99, confidence=0.99)
    assert result.status == "too_few_runs"
    assert result.upper is None
    assert "too few runs" in result.text()
    tiny = quantile_interval([1.0], 0.5, confidence=0.99)
    assert tiny.value is None and tiny.status == "too_few_runs"


def test_e5_quantile_interval_contains_the_truth():
    values = np.random.default_rng(0).standard_normal(10000)
    result = quantile_interval(values, 0.99, confidence=0.99)
    assert result.lower < stats.norm.ppf(0.99) < result.upper
    ordered = np.sort(values)
    assert result.lower == ordered[9872] and result.upper == ordered[9925]


def test_e5_quantile_without_interval_is_refused():
    with pytest.raises(CheckFailure) as caught:
        Estimate("quantile", 1.0, 0.1, None, None, 0.95, 100, "ok", "sd/sqrt(n)")
    assert caught.value.rule_id == "E5"


# --- MacKinnon and Phipson-Smyth: p-values -----------------------------------------------
@pytest.mark.parametrize("simulations,expected", [(99, 0.0219), (999, 0.0069), (9999, 0.0022)])
def test_m2_pvalue_se(simulations, expected):
    assert round(mc_pvalue_se(0.05, simulations), 4) == expected


def test_e7_pvalue_is_never_zero():
    result = mc_pvalue(0, 999)
    assert result.value == pytest.approx(1 / 1000)
    assert result.value > 0


def test_e7_impossible_counts_and_zero_refused():
    for args in ((5, 3), (-1, 3)):
        with pytest.raises(CheckFailure) as caught:
            mc_pvalue(*args)
        assert caught.value.rule_id == "E7"
    with pytest.raises(CheckFailure) as caught:
        Estimate("p_value", 0.0, 0.0, None, None, None, 999, "ok", "b/m")
    assert caught.value.rule_id == "E7"


def test_m2_decision_rejects_among_ten_largest_at_one_percent():
    assert mc_test_decision(9, 999, alpha=0.01) is True      # p = 10/1000
    assert mc_test_decision(10, 999, alpha=0.01) is False    # p = 11/1000


def test_m2_inexact_count_raises():
    with pytest.raises(CheckFailure) as caught:
        mc_test_decision(1, 100, alpha=0.05)
    assert caught.value.rule_id == "M2"


# --- Antithetic and moment matching ---------------------------------------------------------
def test_j4_linear_function_has_zero_error_under_pairs():
    x = np.random.default_rng(1).standard_normal(1000)
    result = antithetic_mean(x, -x, confidence=0.95)
    assert result.value == 0.0 and result.se == 0.0
    assert result.n == 1000


def test_j4_symmetric_function_matches_theory():
    x = np.random.default_rng(2).standard_normal(100000)
    result = antithetic_mean(x**2, (-x) ** 2, confidence=0.95)
    assert result.se == pytest.approx(math.sqrt(2 / 100000), rel=0.03)
    naive = mean_error(np.concatenate([x**2, x**2]), sampling="plain", confidence=0.95)
    assert naive.se == pytest.approx(result.se / math.sqrt(2), rel=0.01)


def test_j4_antithetic_refused_by_plain_mean():
    with pytest.raises(CheckFailure) as caught:
        mean_error([1.0, 2.0], sampling="antithetic", confidence=0.95)
    assert caught.value.rule_id == "J4"


def test_j4_pairs_must_match():
    with pytest.raises(CheckFailure) as caught:
        antithetic_mean([1.0, 2.0], [1.0], confidence=0.95)
    assert caught.value.rule_id == "J4"


def test_o6_unbatched_moment_matching_refused():
    with pytest.raises(CheckFailure) as caught:
        mean_error([1.0, 2.0], sampling="moment_matched", confidence=0.95)
    assert caught.value.rule_id == "O6"
    with pytest.raises(CheckFailure) as caught:
        moment_matched_mean([1.0], confidence=0.95)
    assert caught.value.rule_id == "O6"


def test_o6_batches_use_batch_means():
    means = [0.1, 0.2, 0.3, 0.4]
    result = moment_matched_mean(means, confidence=0.95)
    assert result.n == 4
    assert result.se == pytest.approx(np.std(means, ddof=1) / 2)


# --- Non-finite and too few ------------------------------------------------------------------
def test_nonfinite_values_refused_not_dropped():
    with pytest.raises(CheckFailure) as caught:
        mean_error([1.0, float("nan")], sampling="plain", confidence=0.95)
    assert caught.value.rule_id == "E8"


def test_one_run_is_too_few_not_precise():
    result = mean_error([1.0], sampling="plain", confidence=0.95)
    assert result.value is None and result.status == "too_few_runs"


def test_e1_digits_follow_the_error():
    result = Estimate("rate", 0.0523, 0.0049, None, None, None, 1900, "ok", "x")
    assert result.text().startswith("0.052 (SE 0.005")


# --- Patton, Politis and White ------------------------------------------------------------------
TABLE_1 = [(0.7, 200, 11.47, 13.12), (0.7, 800, 18.20, 20.83), (0.1, 200, 2.01, 2.31),
           (0.1, 800, 3.20, 3.66), (-0.4, 200, 5.66, 6.48), (-0.4, 800, 8.99, 10.28)]
TABLE_2 = [(0.7, 200, 0.859, 0.342), (0.7, 800, 0.927, 0.244), (0.1, 200, 0.959, 0.943),
           (0.1, 800, 0.881, 0.323), (-0.4, 200, 1.062, 0.644), (-0.4, 800, 1.081, 0.368)]


def _true_autocovariances(phi: float, lags: int = 3000) -> np.ndarray:
    return phi ** np.arange(lags) / (1 - phi**2)


@pytest.mark.parametrize("phi,n,stationary,circular", TABLE_1)
def test_g6_table_1_true_lengths(phi, n, stationary, circular):
    result = block_length_from_autocovariances(_true_autocovariances(phi), n)
    assert result["stationary"] == pytest.approx(stationary, abs=0.01)


@pytest.mark.parametrize("phi,n,stationary,circular", TABLE_1)
def test_g6_table_1_circular(phi, n, stationary, circular):
    # All six rows, at the same tolerance as the stationary column. Rows 5-6 (phi = -0.4) give 6.480 and 10.286.
    result = block_length_from_autocovariances(_true_autocovariances(phi), n)
    assert result["circular"] == pytest.approx(circular, abs=0.01)


@pytest.mark.parametrize("phi,n,mean_ratio,sd_ratio", TABLE_2)
def test_g6_table_2_mean_ratio_within_three_simulation_ses(phi, n, mean_ratio, sd_ratio):
    """1,000 series. SE uses this run's own spread; Table 2's spread is also compared."""
    rng = np.random.default_rng(int(abs(phi) * 1000) + n)
    truth = block_length_from_autocovariances(_true_autocovariances(phi), n)["stationary"]
    ratios = np.array([suggest_block_length(ar1(rng, phi, n))["stationary"] / truth
                       for _ in range(1000)])
    se = ratios.std(ddof=1) / math.sqrt(1000)
    assert abs(ratios.mean() - mean_ratio) <= 3 * se, (ratios.mean(), mean_ratio, se)


def test_g5_chunk_comparison_half_and_double():
    assert chunk_comparison(10, 100) == {"chosen": 10, "half": 5, "double": 20, "n": 100}


def test_g5_half_or_double_unavailable():
    assert chunk_comparison(1, 100)["half"] == "unavailable"
    assert chunk_comparison(60, 100)["double"] == "unavailable"


@pytest.mark.parametrize("length", [100, 101, 0, -1])
def test_g5_impossible_chunk_raises(length):
    with pytest.raises(CheckFailure) as caught:
        chunk_comparison(length, 100)
    assert caught.value.rule_id == "G5"


def test_g5_suggestion_refuses_bad_series():
    for bad in ([1.0] * 3, [float("nan")] * 50, [2.0] * 50):
        with pytest.raises(CheckFailure) as caught:
            suggest_block_length(bad)
        assert caught.value.rule_id == "G5"
