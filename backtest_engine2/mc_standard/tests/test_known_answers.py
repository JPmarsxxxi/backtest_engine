"""Acceptance 17-20: data families, controls, gate, stop rules."""
from __future__ import annotations

import os

import numpy as np
import pytest
from scipy import stats

from mc_standard import CheckFailure, Report, RunGuard, RunPlan, gate_rate
from mc_standard.gate import certify
from mc_standard.known_answers import makers
from mc_standard.known_answers.battery import battery_null, measure_coverage, measure_false_alarm
from mc_standard.known_answers.controls import run_controls
from mc_standard.known_answers.makers import CASES, KINDS, edge_statistic, make, per_date_edge
from mc_standard.known_answers.methods import (block_bootstrap_interval, date_mean_interval, date_shuffle_test,
                                               date_ttest, iid_bootstrap_interval, running_se_stop,
                                               time_shift_test)
from mc_standard.known_answers.stop_rules import evaluate_stop_rule
from mc_standard.plan import FAMILIES
from mc_standard.tests.helpers import make_plan, plan_fields

WORKERS = max(1, (os.cpu_count() or 2) - 1)
PARAMS = [(kind, case) for kind in KINDS for case in CASES]


# --- Acceptance 17: families exist and have the properties they claim ------------------------------
@pytest.mark.parametrize("kind,case", PARAMS)
def test_each_family_has_both_versions_and_recovers_planted_size(kind, case):
    rng = np.random.default_rng(100)
    for version in makers.VERSIONS:
        draws = [make(case, version, kind, rng) for _ in range(400)]
        values = np.array([edge_statistic(d.signal, d.answer) for d in draws])
        truth = draws[0].true_edge
        assert abs(values.mean() - truth) <= 3.5 * values.std(ddof=1) / 20, (version, values.mean(), truth)
        if version == "planted":
            assert truth > 0
        else:
            assert truth == 0


def test_family_requests_are_checked():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        make("nope", "planted", "panel", rng)


def _pooled_abs_autocorr(series: np.ndarray) -> float:
    x = np.abs(series)
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def test_tidy_has_no_tails_or_memory():
    rng = np.random.default_rng(1)
    a = np.concatenate([make("tidy", "no_edge", "price_path", rng).answer for _ in range(50)])
    assert abs(stats.kurtosis(a)) < 0.2
    assert abs(_pooled_abs_autocorr(a)) < 0.03


def test_fat_tails_family_has_heavy_tails_and_volatility_clusters():
    rng = np.random.default_rng(2)
    kurts, clusters = [], []
    for _ in range(100):
        a = make("fat_tails", "no_edge", "price_path", rng).answer
        kurts.append(stats.kurtosis(a))
        clusters.append(_pooled_abs_autocorr(a))
    assert np.median(kurts) > 1.0
    assert np.mean(clusters) > 0.05
    panel = make("fat_tails", "no_edge", "panel", rng)
    assert np.median(stats.kurtosis(panel.answer, axis=0)) > 1.0


def test_slow_family_is_slow_with_zero_true_edge():
    rng = np.random.default_rng(3)
    path = make("slow_signals", "no_edge", "price_path", rng)
    assert np.corrcoef(path.signal[:-1], path.signal[1:])[0, 1] > 0.85
    assert np.corrcoef(path.answer[:-1], path.answer[1:])[0, 1] > 0.85
    assert path.true_edge == 0
    panel = make("slow_signals", "no_edge", "panel", rng)
    first_half, second_half = panel.signal[:125].mean(axis=0), panel.signal[125:].mean(axis=0)
    assert np.corrcoef(first_half, second_half)[0, 1] > 0.4  # A persistent trait per stock.


def test_few_assets_are_few_and_linked_assets_share_date_shocks():
    rng = np.random.default_rng(4)
    assert make("few_assets", "no_edge", "panel", rng).answer.shape[1] == 5
    linked = make("linked_assets", "no_edge", "panel", rng)
    assert linked.answer.shape[1] >= 100
    per_date = per_date_edge(linked.signal, linked.answer)
    tidy = per_date_edge(*(lambda d: (d.signal, d.answer))(make("tidy", "no_edge", "panel", rng)))
    assert per_date.std() > 3 * tidy.std()  # The whole date moves together.


def test_prices_follow_the_answer():
    data = make("tidy", "no_edge", "price_path", np.random.default_rng(5))
    prices = data.prices()
    assert prices.shape[0] == data.answer.shape[0] + 1
    assert np.allclose(np.log(prices[1:] / prices[:-1]), data.answer * makers.PATH_SCALE)


# --- Acceptance 18: controls at the stated precision ----------------------------------------------
def test_controls_at_full_precision():
    result = run_controls(workers=WORKERS)
    assert result["suite_valid"], result["controls"]
    for row in result["controls"]:
        assert row["n"] == 1900 and row["full_precision"] is True
        assert row["se"] <= 0.012
    correct = [r for r in result["controls"] if r["expected"] == ["pass"]]
    assert all(r["outcome"] == "pass" for r in correct) and len(correct) == 2


# --- Acceptance 19: gate on synthetic counts -------------------------------------------------------
@pytest.mark.parametrize("events,outcome", [(200, "fail"), (95, "pass"), (50, "too_cautious"), (74, "pass"),
                                            (120, "pass"), (121, "fail"), (70, "too_cautious")])
def test_gate_false_alarm_outcomes(events, outcome):
    assert gate_rate(events, 1900, measure="false_alarm", nominal=0.05).outcome == outcome


@pytest.mark.parametrize("events,outcome", [(1700, "fail"), (1805, "pass"), (1880, "too_cautious")])
def test_gate_coverage_outcomes(events, outcome):
    assert gate_rate(events, 1900, measure="coverage", nominal=0.95).outcome == outcome


def test_gate_uses_exact_99_percent_interval():
    from scipy.stats import beta
    result = gate_rate(115, 1900, measure="false_alarm", nominal=0.05)
    assert result.lower == pytest.approx(beta.ppf(0.005, 115, 1786))
    assert result.upper == pytest.approx(beta.ppf(0.995, 116, 1785))


def test_gate_zero_events_in_a_large_run_is_too_cautious_not_a_false_precise_pass():
    result = gate_rate(0, 1900, measure="false_alarm", nominal=0.05)
    assert result.outcome == "too_cautious" and result.upper > 0 and result.se > 0


def test_gate_precision_targets():
    assert gate_rate(95, 1900, measure="false_alarm", nominal=0.05).full_precision is True
    assert gate_rate(45, 899, measure="false_alarm", nominal=0.05).full_precision is False
    assert gate_rate(1000, 2500, measure="power", nominal=None).full_precision is True
    assert gate_rate(100, 2499, measure="power", nominal=None).full_precision is False
    assert gate_rate(1000, 2500, measure="power", nominal=None).outcome == "reported"


def test_gate_refuses_unknown_measure_or_missing_nominal():
    with pytest.raises(CheckFailure):
        gate_rate(1, 10, measure="vibes", nominal=0.05)
    with pytest.raises(CheckFailure):
        gate_rate(1, 10, measure="false_alarm", nominal=None)


def _record(outcome="pass", full=True, families=FAMILIES, method="my_rule", measure="coverage"):
    results = {f: gate_rate({"pass": 1805, "fail": 1600, "too_cautious": 1880}[outcome], 1900 if full else 1900,
                            measure=measure, nominal=0.95) for f in families}
    return certify(method, measure, results, seed=1)


def test_certify_needs_every_family_at_full_precision():
    assert _record()["passed"] is True
    assert _record("too_cautious")["passed"] is True
    assert _record("fail")["passed"] is False
    missing = _record(families=FAMILIES[:-1])
    assert missing["passed"] is False and missing["missing_families"] == ["linked_assets"]
    low = certify("x", "false_alarm", {f: gate_rate(5, 100, measure="false_alarm", nominal=0.05)
                                       for f in FAMILIES}, seed=1)
    assert low["passed"] is False


def test_known_answer_passed_only_with_a_record():
    plan = make_plan()
    report = Report(plan, RunGuard(plan, [], out_dir=None), title="x")
    from mc_standard.tests.test_plan_and_results import _run
    report.record_run(_run())
    assert report.finish()["known_answer_passed"] is False
    with pytest.raises(CheckFailure) as caught:
        report.add_known_answer({})
    assert caught.value.rule_id == "A5"
    report.add_known_answer(_record())
    assert report.finish()["known_answer_passed"] is True
    report.add_known_answer(_record("fail"))
    assert report.finish()["known_answer_passed"] is False


# --- Acceptance 20: stop rules --------------------------------------------------------------------
def test_uncertified_stop_rule_refused_by_plan():
    refused = [
        {"mode": "stop_rule", "stop_rule_id": "my_rule", "gate_record": {}},
        {"mode": "stop_rule", "stop_rule_id": "my_rule", "gate_record": _record("fail")},
        {"mode": "stop_rule", "stop_rule_id": "my_rule", "gate_record": _record(families=FAMILIES[:-1])},
        {"mode": "stop_rule", "stop_rule_id": "other_rule", "gate_record": _record()},
        {"mode": "stop_rule", "stop_rule_id": "my_rule", "gate_record": _record(measure="false_alarm")},
        {"mode": "stop_rule", "stop_rule_id": "my_rule"},
    ]
    for run_count in refused:
        with pytest.raises(CheckFailure) as caught:
            RunPlan(**plan_fields(run_count=run_count))
        assert caught.value.rule_id == "N8", run_count


def test_certified_stop_rule_accepted_and_round_trips():
    plan = RunPlan(**plan_fields(run_count={"mode": "stop_rule", "stop_rule_id": "my_rule",
                                            "gate_record": _record()}))
    assert RunPlan.from_json(plan.to_json()) == plan


def test_naive_running_se_rule_can_be_evaluated_on_every_family():
    """The gate measures it on every family at stated precision, and N8 reads the result."""
    record = evaluate_stop_rule(running_se_stop, "running_se_pilot_10", kind="panel", pilot=10,
                                master_seed=20261109, workers=WORKERS)
    assert set(record["families"]) == set(FAMILIES)
    for family in FAMILIES:
        result = record["families"][family]
        assert result["n"] == 1900 and result["full_precision"] is True
        assert result["outcome"] in ("pass", "fail", "too_cautious")
    assert any(r["outcome"] == "fail" for r in record["families"].values()), record["families"]
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**plan_fields(run_count={"mode": "stop_rule", "stop_rule_id": "running_se_pilot_10",
                                         "gate_record": record}))
    assert caught.value.rule_id == "N8"


def test_running_se_rule_stops_at_the_target():
    rng = np.random.default_rng(0)
    mean, se, runs = running_se_stop(lambda: rng.normal(), pilot=10, target_se=0.1, max_runs=5000)
    assert se <= 0.1 and runs >= 10


# --- Reference methods behave as the sources say -----------------------------------------------------
def test_time_shift_is_conservative_on_slow_data():
    """M5: valid and conservative, so it must not be clearly above nominal."""
    measured = measure_false_alarm(time_shift_test, "slow_signals", "price_path", runs=1900,
                                   master_seed=7, workers=WORKERS)
    assert measured.gate.outcome in ("pass", "too_cautious"), measured.gate
    assert measured.gate.full_precision


def test_date_ttest_fails_on_slow_and_passes_on_tidy():
    tidy = measure_false_alarm(date_ttest, "tidy", "price_path", runs=1900, master_seed=8, workers=WORKERS)
    slow = measure_false_alarm(date_ttest, "slow_signals", "price_path", runs=1900, master_seed=8, workers=WORKERS)
    assert tidy.gate.outcome == "pass" and slow.gate.outcome == "fail"


def test_interval_coverage_measured_with_bias():
    tidy = measure_coverage(date_mean_interval, "tidy", "price_path", "planted", runs=1900, master_seed=9,
                            workers=WORKERS)
    assert tidy.gate.outcome in ("pass", "too_cautious")
    assert abs(tidy.bias["value"]) <= 3 * tidy.bias["se"]
    slow = measure_coverage(iid_bootstrap_interval, "slow_signals", "price_path", "planted", runs=1900,
                            master_seed=9, workers=WORKERS)
    assert slow.gate.outcome == "fail"


def test_longer_blocks_help_slow_data_coverage():
    short = measure_coverage(block_bootstrap_interval(2), "slow_signals", "price_path", "no_edge", runs=400,
                             master_seed=10, workers=WORKERS)
    long = measure_coverage(block_bootstrap_interval(100), "slow_signals", "price_path", "no_edge", runs=400,
                            master_seed=10, workers=WORKERS)
    assert long.gate.rate > short.gate.rate
    assert short.gate.full_precision is False  # Reduced precision is never reported as full.


def test_battery_reports_by_family_with_seed_and_hash():
    record = battery_null(date_ttest, "date_ttest", "panel", master_seed=11, workers=WORKERS, runs=300,
                          power_runs=300)
    assert set(record["families"]) == set(CASES) and set(record["power"]) == set(CASES)
    assert record["seed"] == 11 and len(record["code_hash"]) == 64
    assert record["passed"] is False  # 300 runs is reduced precision, so it cannot pass.
    assert record["power"]["tidy"]["measure"] == "power"


def test_shuffle_preserves_correct_pairing_statistic():
    """The fast date-shuffle pairing must equal a slow direct calculation."""
    rng = np.random.default_rng(12)
    data = make("tidy", "no_edge", "panel", rng)
    from mc_standard.known_answers.methods import _pairings
    pairing = _pairings(data.signal, data.answer)
    assert np.trace(pairing) / pairing.shape[0] == pytest.approx(edge_statistic(data.signal, data.answer))
    order = rng.permutation(pairing.shape[0])
    assert pairing[np.arange(pairing.shape[0]), order].mean() == pytest.approx(
        edge_statistic(data.signal, data.answer[order]))
    assert date_shuffle_test(data, rng) > 0
