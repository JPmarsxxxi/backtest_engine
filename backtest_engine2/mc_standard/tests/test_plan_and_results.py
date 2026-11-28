"""Acceptance 4-8, 11, 13, 15, 16, 37-42: plans, guards, replay, reports, contracts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mc_standard import (PRICE_FREE_LINE, STABILITY_WORDING, CheckFailure, Override, Report,
                         RunGuard, RunPlan, abs_return_autocorr, at_time_scale, check_realism,
                         check_results, check_routine_keeps_stream, check_sealed, chunk_comparison,
                         code_hash, final_estimate, gain_loss_asymmetry, guarded_ratio,
                         kurtosis_stat, load_frozen_spec, mean_error, pilot_then_fixed,
                         quantile_interval, rate_interval, replay, run_repetitions,
                         squared_return_autocorr, stream, tail_index, write_decisions_needed)
from mc_standard.failures import OVERRIDABLE, RULES
from mc_standard.plan import PLAN_FIELDS
from mc_standard.tests.helpers import (card, failing_rep, global_seeding_routine, good_routine,
                                       luck_fields, make_plan, normal_rep, plan_fields,
                                       rare_failing_rep, reseeding_routine, stability_fields,
                                       two_outputs_rep)

PACKAGE = Path(__file__).resolve().parents[1]
ENGINE_ROOT = PACKAGE.parent


def _report(plan=None, overrides=(), out_dir=None, title="Made-up average"):
    plan = plan or make_plan()
    return Report(plan, RunGuard(plan, overrides, out_dir=out_dir), title=title)


def _run(count=40, master_seed=20261109, namespace="final", fn=normal_rep, share=0.01, guard=None):
    return run_repetitions(fn, master_seed=master_seed, namespace=namespace, count=count, workers=1,
                           max_failed_share=share, guard=guard)


def _finished_report(plan=None, overrides=()):
    report = _report(plan, overrides)
    run = _run()
    report.record_run(run)
    report.add_number("average", mean_error(run.values, sampling="plain", confidence=0.95))
    return report


# --- Acceptance 4: imports -----------------------------------------------------------------
def test_importing_package_does_not_import_old_code():
    code = ("import sys, mc_standard; bad=[m for m in sys.modules if m.split('.')[0] in "
            "('backtest','signal_eval')]; assert not bad, bad; "
            "assert 'mc_standard.audit' not in sys.modules; assert 'pandas' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ENGINE_ROOT)


def test_checks_import_only_stdlib_numpy_scipy():
    allowed = set(sys.stdlib_module_names) | {"numpy", "scipy"}
    for path in PACKAGE.glob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")) and not stripped.startswith("from ."):
                assert stripped.split()[1].split(".")[0] in allowed, (path.name, stripped)


# --- Acceptance 5 and 37: plan fields and JSON ------------------------------------------------
@pytest.mark.parametrize("field", PLAN_FIELDS)
def test_missing_field_raises(field):
    fields = plan_fields()
    del fields[field]
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**fields)
    assert caught.value.rule_id == "A1"
    assert field in caught.value.found["missing"]


def test_unknown_field_raises():
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**plan_fields(), max_failed_shares=0.1)
    assert caught.value.rule_id == "A1"


@pytest.mark.parametrize("field", ["plain_question", "randomised", "kept", "estimand"])
def test_blank_text_raises(field):
    with pytest.raises(CheckFailure) as caught:
        make_plan(**{field: "  "})
    assert caught.value.rule_id == "A1"


def test_plan_is_frozen():
    plan = make_plan()
    with pytest.raises(AttributeError):
        plan.master_seed = 1


@pytest.mark.parametrize("fields", [plan_fields(), luck_fields(), stability_fields(),
                                    plan_fields(check_type="what_if_risk", generator_card=card(),
                                                realism_limits={"x": [0, 1]}, stretch_length=20)])
def test_plan_round_trips_through_json(fields, tmp_path):
    plan = RunPlan(**fields)
    assert RunPlan.from_json(plan.to_json()) == plan
    assert RunPlan.load(plan.save(tmp_path / "plan.json")) == plan


def test_json_unknown_or_missing_field_raises():
    data = make_plan().to_dict()
    with pytest.raises(CheckFailure):
        RunPlan.from_json(json.dumps({**data, "max_faild_share": 1}))
    del data["master_seed"]
    with pytest.raises(CheckFailure):
        RunPlan.from_json(json.dumps(data))
    with pytest.raises(CheckFailure):
        RunPlan.from_json("{not json")


def test_plan_rule_failures():
    cases = [
        (dict(check_type="monte_carlo"), "Q1"),
        (dict(actor=None), "Q5"),
        (dict(max_failed_share=None), "Q7"),
        (dict(max_failed_share=1.5), "Q7"),
        (dict(master_seed=None), "C5"),
        (dict(master_seed=1.5), "C5"),
        (dict(master_seed=-1), "C5"),
        (dict(run_count={"mode": "pilot_fixed", "pilot_size": 1, "target_error": 1}), "E3"),
        (dict(run_count={"mode": "pilot_fixed", "pilot_size": 10, "target_error": 0}), "E3"),
        (dict(run_count={"mode": "guess"}), "E3"),
        (dict(run_count={"mode": "pilot_fixed", "pilot_size": 10, "target_error": 1, "x": 1}), "A1"),
        (dict(uses_opened_test_data=None), "Q9"),
        (dict(price_free="no"), "Q3"),
        (dict(check_type="what_if_risk"), "L6"),
        (dict(uses_blocks=True), "G7"),
        (dict(uses_blocks=True, chunk_length=10), "G7"),
        (dict(chunk_length=10), "A1"),
    ]
    for changes, rule in cases:
        with pytest.raises(CheckFailure) as caught:
            make_plan(**changes)
        assert caught.value.rule_id == rule, changes


def test_stability_needs_chunks():
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**stability_fields(uses_blocks=False, chunk_length=None, comparison_lengths=None))
    assert caught.value.rule_id == "G7"


def test_generator_without_realism_limits_stops_for_a_human():
    for field in ("realism_limits", "stretch_length"):
        with pytest.raises(CheckFailure) as caught:
            RunPlan(**luck_fields(**{field: None}))
        assert caught.value.rule_id == "Q7"


def test_card_needs_measure_and_text():
    with pytest.raises(CheckFailure) as caught:
        card(measure="unknown")
    assert caught.value.rule_id == "O10"
    with pytest.raises(CheckFailure) as caught:
        card(keeps=" ")
    assert caught.value.rule_id == "A1"


def test_new_generator_needs_only_a_card():
    plan = RunPlan(**luck_fields(generator_card=card(name="any_new_path_model", time_step="1 minute")))
    assert plan.generator_card.name == "any_new_path_model"


def test_b3_card_and_plan_windows_must_agree():
    windowed = card(learning_window=["2015-01-01", "2019-12-31"])
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**luck_fields(generator_card=windowed, learning_window=None))
    assert caught.value.rule_id == "B3"
    RunPlan(**luck_fields(generator_card=windowed, learning_window=["2015-01-01", "2019-12-31"]))


# --- Acceptance 8: sealed and risk-neutral cannot be overridden -----------------------------------
@pytest.mark.parametrize("window,sealed", [
    (["2024-01-01", "2024-06-30"], ["2024-06-30"]),
    (["2020-01-01", "2020-12-31"], [["2020-12-31", "2021-12-31"]]),
    (["2022-01-01", "2022-12-31"], [["2020-01-01", "2023-01-01"]]),
])
def test_sealed_dates_raise(window, sealed):
    with pytest.raises(CheckFailure) as caught:
        make_plan(learning_window=window, sealed_dates=sealed)
    assert caught.value.rule_id == "Q6"


def test_sealed_clear_of_window_is_allowed():
    make_plan(learning_window=["2020-01-01", "2020-12-31"], sealed_dates=[["2021-01-01", "2021-12-31"]])


def test_sealed_dates_cannot_be_overridden():
    plan = make_plan()
    guard = RunGuard(plan, [Override("Q6", "I looked and it is fine", "A human")], out_dir=None)
    with pytest.raises(CheckFailure) as caught:
        try:
            check_sealed(["2020-01-01", "2020-12-31"], ["2020-06-01"])
        except CheckFailure as failure:
            guard.enforce(failure)
    assert caught.value.rule_id == "Q6"
    assert guard.used == []


@pytest.mark.parametrize("check_type", ["luck_test", "what_if_risk"])
def test_risk_neutral_misuse_cannot_be_overridden(check_type):
    fields = luck_fields(check_type=check_type, generator_card=card(measure="risk_neutral"))
    with pytest.raises(CheckFailure) as caught:
        RunPlan(**fields)
    assert caught.value.rule_id == "O10"
    plan = make_plan()
    guard = RunGuard(plan, [Override("O10", "Pricing paths are close enough", "A human")], out_dir=None)
    with pytest.raises(CheckFailure) as caught:
        guard.enforce(CheckFailure("O10", "Wrong measure.", "risk_neutral", "real_world"))
    assert caught.value.rule_id == "O10"


def test_risk_neutral_allowed_in_tool_check():
    make_plan(generator_card=card(measure="risk_neutral"))


# --- Acceptance 7: stop, override, reason saved ------------------------------------------------
def test_broken_rule_stops_a_run():
    with pytest.raises(CheckFailure) as caught:
        _run(count=40, fn=failing_rep)
    assert caught.value.rule_id == "E8"


def test_override_lets_run_continue_and_is_saved(tmp_path):
    plan = make_plan()
    reason = "Investigated: failures come from a made-up rule in this test"
    guard = RunGuard(plan, [Override("E8", reason, "A human")], out_dir=None)
    run = _run(count=40, fn=failing_rep, guard=guard)
    assert run.failed == sum(1 for k in range(40) if k % 5 == 0 or k % 7 == 0)
    report = Report(plan, guard, title="Made-up average")
    report.record_run(run)
    report.add_number("average", mean_error(run.values, sampling="plain", confidence=0.95))
    path = report.save(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["overrides"][0]["reason"] == reason and saved["overrides"][0]["used"] is True
    assert reason in (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert check_results(path).passed


@pytest.mark.parametrize("parts", [("E8", "", "A human"), ("E8", "  ", "A human"), ("E8", "why", ""),
                                   ("", "why", "A human"), ("nope", "why", "A human")])
def test_incomplete_override_raises(parts):
    with pytest.raises(CheckFailure) as caught:
        Override(*parts)
    assert caught.value.rule_id == "Q4"


def test_only_listed_rules_can_be_overridden():
    plan = make_plan()
    guard = RunGuard(plan, [Override("E1", "It is fine", "A human")], out_dir=None)
    with pytest.raises(CheckFailure) as caught:
        guard.enforce(CheckFailure("E1", "No error.", 1.0, "an error"))
    assert caught.value.rule_id == "E1"


@pytest.mark.parametrize("approver", ["agent", "Claude", "the assistant", "AI model"])
def test_agent_cannot_approve(approver):
    with pytest.raises(CheckFailure) as caught:
        Override("E8", "fine", approver)
    assert caught.value.rule_id == "Q5"


# --- Acceptance 39: unattended overrides -----------------------------------------------------
def _frozen_spec(tmp_path, overrides, **plan_changes):
    path = tmp_path / "spec.json"
    plan = make_plan(actor="agent_unattended", **plan_changes).to_dict()
    path.write_text(json.dumps({"plan": plan, "overrides": overrides}), encoding="utf-8")
    return path


def test_unattended_refuses_override_made_during_run(tmp_path):
    plan = make_plan(actor="agent_unattended")
    with pytest.raises(CheckFailure) as caught:
        RunGuard(plan, [Override("E8", "I think it is fine", "A human")], out_dir=tmp_path)
    assert caught.value.rule_id == "Q5"
    assert (tmp_path / "DECISIONS_NEEDED.md").exists()


def test_unattended_accepts_and_lists_frozen_override(tmp_path):
    spec = _frozen_spec(tmp_path, [{"rule_id": "E8", "reason": "Known made-up failures",
                                    "approved_by": "A human"}])
    plan, overrides = load_frozen_spec(spec)
    guard = RunGuard(plan, overrides, out_dir=tmp_path)
    run = _run(fn=failing_rep, guard=guard)
    report = Report(plan, guard, title="Made-up average")
    report.record_run(run)
    report.add_number("average", mean_error(run.values, sampling="plain", confidence=0.95))
    saved = json.loads(report.save(tmp_path).read_text(encoding="utf-8"))
    assert saved["overrides"][0]["provenance"] == "frozen_spec"
    assert saved["overrides"][0]["spec_sha256"]
    assert saved["actor"] == "agent_unattended"
    assert check_results(tmp_path / "result.json").passed


def test_frozen_spec_unknown_fields_raise(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"plan": make_plan().to_dict(), "overrides": [], "x": 1}), encoding="utf-8")
    with pytest.raises(CheckFailure):
        load_frozen_spec(bad)


def test_unattended_stop_writes_decision_file(tmp_path):
    plan = make_plan(actor="agent_unattended")
    guard = RunGuard(plan, [], out_dir=tmp_path)
    with pytest.raises(CheckFailure):
        _run(fn=failing_rep, guard=guard)
    assert (tmp_path / "DECISIONS_NEEDED.md").exists()
    stopped = json.loads((tmp_path / "stopped_run.json").read_text(encoding="utf-8"))
    assert stopped["failed_repetitions"][0]["replay"]["k"] == 0
    assert stopped["failed_repetitions"][0]["reason"]


def _stop_inside_guard(tmp_path, error, actor="agent_unattended"):
    plan = make_plan(actor=actor)
    with pytest.raises(type(error)):
        with RunGuard(plan, [], out_dir=tmp_path):
            raise error
    return tmp_path / "DECISIONS_NEEDED.md", json.loads((tmp_path / "stopped_run.json").read_text(encoding="utf-8"))


def test_unattended_rule_failure_raised_directly_by_a_check_is_written_down(tmp_path):
    # mean_error raises J4 itself, never through guard.enforce.
    with pytest.raises(CheckFailure):
        with RunGuard(make_plan(actor="agent_unattended"), [], out_dir=tmp_path):
            mean_error(np.ones(10), sampling="antithetic", confidence=0.95)
    text = (tmp_path / "DECISIONS_NEEDED.md").read_text(encoding="utf-8")
    assert "Rule: J4" in text and "(Recommended)" in text and "a human decides" in text
    assert json.loads((tmp_path / "stopped_run.json").read_text(encoding="utf-8"))["failure"]["rule_id"] == "J4"


def test_unattended_interruption_is_written_down(tmp_path):
    decisions, stopped = _stop_inside_guard(tmp_path, KeyboardInterrupt())
    assert "interrupted" in decisions.read_text(encoding="utf-8")
    assert stopped["failure"]["error"].startswith("KeyboardInterrupt")


def test_unattended_unexpected_error_is_written_down(tmp_path):
    decisions, stopped = _stop_inside_guard(tmp_path, ValueError("made-up crash"))
    text = decisions.read_text(encoding="utf-8")
    assert "ValueError: made-up crash" in text and "No result from this run may be used" in text
    assert "made-up crash" in stopped["failure"]["traceback"]


def test_a_stop_through_enforce_inside_the_guard_is_written_once(tmp_path, monkeypatch):
    from mc_standard import decisions
    calls = []
    real = decisions.write_decisions_needed
    monkeypatch.setattr(decisions, "write_decisions_needed", lambda f, d: (calls.append(f), real(f, d))[1])
    guard = RunGuard(make_plan(actor="agent_unattended"), [], out_dir=tmp_path)
    with pytest.raises(CheckFailure):
        with guard:
            _run(fn=failing_rep, guard=guard)
    assert len(calls) == 1


def test_attended_stop_inside_the_guard_saves_the_run_but_asks_nothing(tmp_path):
    decisions, stopped = _stop_inside_guard(tmp_path, ValueError("made-up crash"), actor="human")
    assert not decisions.exists()
    assert stopped["stopped"] is True


def test_a_finished_run_inside_the_guard_writes_no_stop(tmp_path):
    with RunGuard(make_plan(actor="agent_unattended"), [], out_dir=tmp_path):
        pass
    assert not (tmp_path / "DECISIONS_NEEDED.md").exists()
    assert not (tmp_path / "stopped_run.json").exists()


# --- Acceptance 6 and 15: reports ---------------------------------------------------------------
def test_number_without_error_raises():
    report = _report()
    with pytest.raises(CheckFailure) as caught:
        report.add_number("average", 0.5)
    assert caught.value.rule_id == "E1"


@pytest.mark.parametrize("label", ["Monte Carlo", "monte carlo", " MONTE-CARLO ", "Monte_Carlo!"])
def test_monte_carlo_label_refused(label):
    with pytest.raises(CheckFailure) as caught:
        _report(title=label)
    assert caught.value.rule_id == "Q1"
    report = _report()
    with pytest.raises(CheckFailure):
        report.add_number(label, rate_interval(1, 10, confidence=0.95))


def test_result_states_check_plan_and_generator(tmp_path):
    plan = RunPlan(**luck_fields())
    report = _report(plan)
    report.record_run(_run())
    report.add_realism({"overridden_rules": [], "passed": True})
    report.add_number("p-value", rate_interval(1, 10, confidence=0.95))
    body = json.loads(report.save(tmp_path).read_text(encoding="utf-8"))
    assert body["check_name"] == "Luck test"
    assert "generator made_up_iid_normal" in body["conditional_reading"]
    assert "not a forecast" in body["conditional_reading"]
    assert body["generator_name"] == "made_up_iid_normal"
    assert body["plan"] == plan.to_dict()
    assert body["code_hash"] == code_hash()
    assert "monte carlo" not in body["check_name"].lower()
    assert check_results(tmp_path / "result.json").passed


def test_what_if_risk_names_generator():
    plan = RunPlan(**luck_fields(check_type="what_if_risk"))
    report = _report(plan)
    report.record_run(_run())
    body = report.finish()
    assert body["check_name"] == "What-if risk"
    assert body["conditional_reading"].startswith("If the market behaved like generator made_up_iid_normal")


def _stability_report(tmp_path=None, price_free=False):
    plan = RunPlan(**stability_fields(price_free=price_free))
    report = _report(plan)
    run = _run(count=2000)
    report.record_run(run)
    report.add_range("score", quantile_interval(run.values, 0.05, confidence=0.95),
                     quantile_interval(run.values, 0.95, confidence=0.95))
    report.add_number("average score", mean_error(run.values, sampling="plain", confidence=0.95))
    report.add_clearing_rate("clearing rate", rate_interval(1200, 2000, confidence=0.95))
    report.add_chunk_comparison(chunk_comparison(10, 2000), {
        "chosen": mean_error(run.values, sampling="plain", confidence=0.95),
        "half": mean_error(run.values[:1000], sampling="plain", confidence=0.95),
        "double": mean_error(run.values[1000:], sampling="plain", confidence=0.95)})
    return report


def test_stability_shows_range_first_with_fixed_wording(tmp_path):
    report = _stability_report()
    path = report.save(tmp_path)
    body = json.loads(path.read_text(encoding="utf-8"))
    assert [n["role"] for n in body["numbers"]] == ["range", "range", "number", "clearing_rate"]
    assert body["numbers"][-1]["wording"] == STABILITY_WORDING
    assert STABILITY_WORDING == ("Share of reshuffles clearing the bar. This is not the probability "
                                 "the edge is real; reshuffles centre on the observed score.")
    text = (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert text.index("score: low") < text.index("clearing rate")
    assert STABILITY_WORDING in text
    assert "Chunk length half (5)" in text and "Chunk length double (20)" in text
    assert check_results(path).passed


def test_stability_refuses_clearing_rate_without_range_and_elsewhere():
    report = _report(RunPlan(**stability_fields()))
    with pytest.raises(CheckFailure) as caught:
        report.add_clearing_rate("rate", rate_interval(1, 10, confidence=0.95))
    assert caught.value.rule_id == "Q2"
    with pytest.raises(CheckFailure) as caught:
        _report().add_clearing_rate("rate", rate_interval(1, 10, confidence=0.95))
    assert caught.value.rule_id == "Q2"
    report = _report(RunPlan(**stability_fields()))
    report.record_run(_run())
    with pytest.raises(CheckFailure) as caught:
        report.finish()
    assert caught.value.rule_id == "Q2"


def test_block_plan_must_show_half_and_double():
    report = _report(RunPlan(**stability_fields()))
    run = _run(count=200)
    report.record_run(run)
    report.add_range("score", quantile_interval(run.values, 0.1, confidence=0.9),
                     quantile_interval(run.values, 0.9, confidence=0.9))
    with pytest.raises(CheckFailure) as caught:
        report.finish()
    assert caught.value.rule_id == "G7"


def test_unavailable_length_is_reported():
    report = _stability_report()
    report.add_chunk_comparison(chunk_comparison(1, 2000), {"chosen": rate_interval(1, 10, confidence=0.9)})
    body = report.finish()
    assert body["chunk_comparison"]["half"]["result"] == "unavailable"
    assert body["chunk_comparison"]["double"]["result"] == "unavailable"


def test_price_free_carries_fixed_line(tmp_path):
    body = _stability_report(price_free=True).finish()
    assert PRICE_FREE_LINE == "no prices, no costs, no capacity: not evidence a strategy makes money"
    assert PRICE_FREE_LINE in body["data_labels"]


def test_opened_data_is_labelled():
    body = _finished_report(make_plan(uses_opened_test_data=True)).finish()
    assert any("already-opened" in label for label in body["data_labels"])


def test_report_needs_runs():
    with pytest.raises(CheckFailure) as caught:
        _report().finish()
    assert caught.value.rule_id == "C1"


# --- Acceptance 11 and 13: streams, replay, pilot -----------------------------------------------
def test_replaying_repetition_k_reproduces_saved_value():
    run = _run(count=60)
    for k in (0, 17, 59):
        assert replay(normal_rep, master_seed=20261109, namespace="final", k=k) == run.values[k]


def test_replay_of_failed_repetition_reproduces_failure():
    run = _run(count=40, fn=rare_failing_rep, share=0.1)
    failure = run.failures[0]
    assert failure["replay"]["k"] == 3 and "made-up crash" in failure["reason"]
    with pytest.raises(ValueError):
        replay(rare_failing_rep, **failure["replay"])


def test_one_and_four_workers_give_identical_results():
    kwargs = dict(master_seed=7, namespace="final", count=300, max_failed_share=0.0, guard=None)
    one = run_repetitions(two_outputs_rep, workers=1, **kwargs)
    four = run_repetitions(two_outputs_rep, workers=4, **kwargs)
    assert np.array_equal(one.values, four.values)
    assert one.kept == four.kept and one.end_state == four.end_state


def test_failure_handling_does_not_depend_on_workers():
    kwargs = dict(master_seed=7, namespace="final", count=300, max_failed_share=0.5, guard=None)
    one = run_repetitions(failing_rep, workers=1, **kwargs)
    four = run_repetitions(failing_rep, workers=4, **kwargs)
    assert np.array_equal(one.values, four.values)
    assert [f["replay"] for f in one.failures] == [f["replay"] for f in four.failures]


def test_run_can_be_extended_without_changing_streams():
    whole = _run(count=500)
    first = _run(count=256)
    rest = run_repetitions(normal_rep, master_seed=20261109, namespace="final", count=244, workers=1,
                           max_failed_share=0.01, guard=None, start=256)
    assert np.array_equal(whole.values, np.concatenate([first.values, rest.values]))


def test_streams_differ_by_seed_namespace_and_k():
    draws = [stream(1, "final", 0).random(), stream(2, "final", 0).random(),
             stream(1, "pilot", 0).random(), stream(1, "final", 1).random()]
    assert len(set(draws)) == 4


def test_pilot_runs_excluded_and_streams_differ():
    result = pilot_then_fixed(normal_rep, master_seed=11, pilot_size=100, target_error=0.02,
                              confidence=0.95, workers=1, max_failed_share=0.0, guard=None)
    assert result.final.namespace == "final" and result.pilot.namespace == "pilot"
    expected = np.mean(result.final.values)
    assert result.estimate.value == pytest.approx(expected)
    assert result.estimate.n == result.final_count
    assert not set(result.pilot.values.tolist()) & set(result.final.values.tolist())


def test_pilot_run_refused_as_final_estimate():
    result = pilot_then_fixed(normal_rep, master_seed=11, pilot_size=20, target_error=0.1,
                              confidence=0.95, workers=1, max_failed_share=0.0, guard=None)
    with pytest.raises(CheckFailure) as caught:
        final_estimate(result.pilot, confidence=0.95)
    assert caught.value.rule_id == "N2"


def test_pilot_count_comes_from_pilot_sd():
    result = pilot_then_fixed(normal_rep, master_seed=3, pilot_size=200, target_error=0.01,
                              confidence=0.95, workers=1, max_failed_share=0.0, guard=None)
    sd = np.std(result.pilot.values, ddof=1)
    assert result.final_count == int(np.ceil((sd / 0.01) ** 2))


def test_routine_seed_check():
    check_routine_keeps_stream(good_routine)
    for bad in (reseeding_routine, global_seeding_routine):
        with pytest.raises(CheckFailure) as caught:
            check_routine_keeps_stream(bad)
        assert caught.value.rule_id == "C4"


# --- Edge cases: failures -------------------------------------------------------------------
def test_ratio_blow_up_counts_as_failed_with_reason():
    assert guarded_ratio(1.0, 2.0, min_abs_denominator=1e-6) == 0.5
    run = _run(count=50, fn=failing_rep, share=1.0)
    reasons = {f["rule_id"]: f["reason"] for f in run.failures}
    assert "near zero" in reasons["F3"] and "NaN" in reasons["E8"]


def test_ratio_limit_must_be_stated():
    with pytest.raises(CheckFailure) as caught:
        guarded_ratio(1.0, 2.0, min_abs_denominator=0)
    assert caught.value.rule_id == "Q7"


def test_under_the_limit_count_is_shown():
    run = _run(count=100, fn=rare_failing_rep, share=0.05)
    assert run.failed == 1 and run.completed == 99


def test_failed_share_must_be_stated():
    with pytest.raises(CheckFailure) as caught:
        _run(share=None)
    assert caught.value.rule_id == "Q7"


# --- Acceptance 16: realism ---------------------------------------------------------------
def _realism_data():
    rng = np.random.default_rng(5)
    return rng.standard_normal(2000), [rng.standard_normal(1000) for _ in range(5)]


def test_realism_needs_user_limits():
    real, generated = _realism_data()
    for limits in (None, {}):
        with pytest.raises(CheckFailure) as caught:
            check_realism(real, generated, [abs_return_autocorr(1)], limits, 250, None)
        assert caught.value.rule_id == "Q7"


def test_realism_shows_min_median_max_across_stretches():
    real, generated = _realism_data()
    stat = abs_return_autocorr(1)
    report = check_realism(real, generated, [stat], {stat.name: [-0.2, 0.2]}, 250, None)
    wobble = report["statistics"][0]["real_stretches"]
    assert wobble["min"] <= wobble["median"] <= wobble["max"] and wobble["stretches"] == 8
    assert report["passed"] is True and report["reading"] == "not disproved"


def test_realism_too_few_stretches_is_unavailable_and_limits_still_apply():
    real, generated = _realism_data()
    stat = abs_return_autocorr(1)
    report = check_realism(real[:300], generated, [stat], {stat.name: [-0.2, 0.2]}, 250, None)
    assert report["statistics"][0]["real_stretches"] == "unavailable"
    with pytest.raises(CheckFailure) as caught:
        check_realism(real[:300], generated, [stat], {stat.name: [0.9, 1.0]}, 250, None)
    assert caught.value.rule_id == "I1"


@pytest.mark.parametrize("secondary", [kurtosis_stat(), squared_return_autocorr(1)])
def test_realism_cannot_pass_on_secondary_alone(secondary):
    real, generated = _realism_data()
    with pytest.raises(CheckFailure) as caught:
        check_realism(real, generated, [secondary], {secondary.name: [-100, 100]}, 250, None)
    assert caught.value.rule_id == "I3"


def test_secondary_statistic_cannot_decide():
    real, generated = _realism_data()
    primary, secondary = abs_return_autocorr(1), kurtosis_stat()
    limits = {primary.name: [-0.2, 0.2], secondary.name: [50, 60]}
    report = check_realism(real, generated, [primary, secondary], limits, 250, None)
    assert report["passed"] is True
    assert [r["within_limits"] for r in report["statistics"]] == [True, False]


def test_primary_statistic_needs_a_limit():
    real, generated = _realism_data()
    with pytest.raises(CheckFailure) as caught:
        check_realism(real, generated, [abs_return_autocorr(1), gain_loss_asymmetry(0.05)],
                      {"abs_return_autocorr_lag1": [0, 1]}, 250, None)
    assert caught.value.rule_id == "Q7"


def test_simple_null_needs_override_and_is_labelled(tmp_path):
    real, generated = _realism_data()
    stat = abs_return_autocorr(1)
    plan = RunPlan(**luck_fields(realism_limits={stat.name: [0.9, 1.0]}))
    guard = RunGuard(plan, [Override("I1", "Deliberately simple null; it fails on purpose", "A human")], out_dir=None)
    realism = check_realism(real, generated, [stat], plan.realism_limits, 250, guard)
    assert realism["passed"] is False and realism["overridden_rules"] == ["I1"]
    report = Report(plan, guard, title="Simple null")
    report.record_run(_run())
    report.add_realism(realism)
    report.add_number("p-value", rate_interval(1, 10, confidence=0.95))
    path = report.save(tmp_path)
    body = json.loads(path.read_text(encoding="utf-8"))
    assert any("failed realism" in label for label in body["data_labels"])
    assert check_results(path).passed


def test_supplied_statistics_compute():
    rng = np.random.default_rng(9)
    pareto = rng.pareto(3.0, 200000) * rng.choice([-1, 1], 200000)
    result = tail_index(100, 0.95).function(pareto)
    assert result["lower"] < 3.0 < result["upper"]
    assert 2.4 < result["value"] < 3.6
    skewed = np.concatenate([rng.normal(0.01, 0.5, 950), rng.normal(-3, 0.5, 50)])
    assert gain_loss_asymmetry(0.02).function(skewed) > 1.5
    scaled = at_time_scale(abs_return_autocorr(1), 5)
    assert scaled.name == "abs_return_autocorr_lag1_scale5"
    assert isinstance(scaled.function(rng.standard_normal(1000)), float)
    with pytest.raises(CheckFailure):
        at_time_scale(abs_return_autocorr(1), 0)


# --- Acceptance 38: every failure carries every part -----------------------------------------------
def test_every_enforced_rule_has_title_and_next_steps():
    for rule_id, info in RULES.items():
        failure = CheckFailure(rule_id, "plain message", "found", "expected")
        data = failure.to_dict()
        assert data["rule_id"] == rule_id and data["message"] == "plain message"
        assert data["found"] and data["expected"] and data["next_steps"]
        assert info.title


def test_never_overridable_rules_do_not_offer_an_override():
    for rule_id in ("Q6", "O10"):
        assert not any("Override" in step for step in RULES[rule_id].next_steps)
        assert rule_id not in OVERRIDABLE


RULE_TRIGGERS = {
    "A1": lambda: make_plan(plain_question=""),
    "B3": lambda: RunPlan(**luck_fields(generator_card=card(learning_window=["2015-01-01", "2016-01-01"]))),
    "C5": lambda: make_plan(master_seed="clock"),
    "E3": lambda: make_plan(run_count={}),
    "E7": lambda: __import__("mc_standard").mc_pvalue(9, 3),
    "G5": lambda: chunk_comparison(10, 5),
    "G7": lambda: make_plan(uses_blocks=True),
    "L6": lambda: make_plan(check_type="what_if_risk"),
    "N8": lambda: make_plan(run_count={"mode": "stop_rule", "stop_rule_id": "x", "gate_record": {}}),
    "O10": lambda: card(measure="?"),
    "Q1": lambda: make_plan(check_type="?"),
    "Q3": lambda: make_plan(price_free=None),
    "Q4": lambda: Override("E8", "", "x"),
    "Q5": lambda: make_plan(actor="robot"),
    "Q6": lambda: check_sealed(["2020-01-01", "2020-01-02"], ["2020-01-01"]),
    "Q7": lambda: make_plan(max_failed_share=None),
    "Q9": lambda: make_plan(uses_opened_test_data="?"),
}


@pytest.mark.parametrize("rule_id", sorted(RULE_TRIGGERS))
def test_failures_raised_in_real_use_carry_all_parts(rule_id):
    with pytest.raises(CheckFailure) as caught:
        RULE_TRIGGERS[rule_id]()
    failure = caught.value
    assert failure.rule_id == rule_id
    assert failure.message and failure.next_steps
    assert failure.found is not None or failure.expected is not None


# --- Acceptance 40: check_results --------------------------------------------------------------
def _saved(tmp_path, plan=None, overrides=()):
    return _finished_report(plan, overrides).save(tmp_path)


def _tamper(path, change, rehash=True):
    from mc_standard.results import _content_hash
    body = json.loads(path.read_text(encoding="utf-8"))
    change(body)
    if rehash and "content_hash" in body:
        body["content_hash"] = _content_hash(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_check_results_passes_valid_result(tmp_path):
    outcome = check_results(_saved(tmp_path))
    assert outcome.passed and outcome.rule_ids == ()


@pytest.mark.parametrize("change,rule", [
    (lambda b: b["numbers"][0]["estimate"].update(se=None, lower=None, upper=None), "E1"),
    (lambda b: b.pop("overrides"), "Q4"),
    (lambda b: b.pop("plain_question"), "K1"),
    (lambda b: b.pop("conditional_reading"), "K1"),
    (lambda b: b.update(conditional_reading="It works."), "L6"),
    (lambda b: b.update(code_hash="0" * 64), "Q8"),
    (lambda b: b["repetitions"].update(failed=3), "Q8"),
    (lambda b: b["failures"].append({"reason": "x", "replay": {"k": 1}}), "Q8"),
    (lambda b: b["repetitions"]["runs"][0].update(replay=None), "C1"),
    (lambda b: b.update(title="Monte Carlo"), "Q1"),
    (lambda b: b.update(check_name="Stability check"), "Q1"),
    (lambda b: b.update(known_answer_passed=True), "A5"),
    (lambda b: b["plan"].update(master_seed=None), "C5"),
    (lambda b: b["plan"].update(price_free=True), "Q3"),
    (lambda b: b["plan"].update(uses_opened_test_data=True), "Q9"),
])
def test_check_results_fails_each_break(tmp_path, change, rule):
    path = _tamper(_saved(tmp_path), change)
    outcome = check_results(path)
    assert not outcome.passed
    assert rule in outcome.rule_ids, outcome.failures


def test_check_results_detects_edit_without_rehash(tmp_path):
    path = _tamper(_saved(tmp_path), lambda b: b["numbers"][0]["estimate"].update(value=99.0), rehash=False)
    assert "Q8" in check_results(path).rule_ids


def test_check_results_detects_truncation(tmp_path):
    path = _saved(tmp_path)
    path.write_text(path.read_text(encoding="utf-8")[:200], encoding="utf-8")
    assert check_results(path).rule_ids == ("Q8",)


def test_check_results_flags_unlisted_override(tmp_path):
    plan = make_plan()
    guard = RunGuard(plan, [Override("E8", "known", "A human")], out_dir=None)
    report = Report(plan, guard, title="x average")
    report.record_run(_run(fn=failing_rep, guard=guard))
    path = report.save(tmp_path)
    assert check_results(path).passed
    path = _tamper(path, lambda b: b.update(overrides=[]))
    assert "E8" in check_results(path).rule_ids


def test_check_results_unattended_needs_frozen_override(tmp_path):
    spec = _frozen_spec(tmp_path, [{"rule_id": "E8", "reason": "known", "approved_by": "A human"}])
    plan, overrides = load_frozen_spec(spec)
    guard = RunGuard(plan, overrides, out_dir=None)
    report = Report(plan, guard, title="x average")
    report.record_run(_run(fn=failing_rep, guard=guard))
    path = report.save(tmp_path)
    path = _tamper(path, lambda b: b["overrides"][0].update(provenance="created_in_run"))
    assert "Q5" in check_results(path).rule_ids


def test_check_results_cli_exit_codes(tmp_path):
    good = _saved(tmp_path)
    run = lambda *args: subprocess.run([sys.executable, "-m", "mc_standard.check_results", *args],
                                       capture_output=True, text=True, cwd=ENGINE_ROOT)
    passed = run(str(good))
    assert passed.returncode == 0 and passed.stdout.startswith("PASS"), passed.stderr
    bad = tmp_path / "bad.json"
    shutil.copy(good, bad)
    _tamper(bad, lambda b: b.pop("plain_question"))
    failed = run(str(bad))
    assert failed.returncode == 1 and "K1" in failed.stdout
    assert run().returncode == 2


# --- Acceptance 41: decisions file ---------------------------------------------------------------
def test_decisions_needed_format(tmp_path):
    failure = CheckFailure("E8", "Too many failed runs.", {"failed": 21}, "at most 20")
    path = write_decisions_needed(failure, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert path.name == "DECISIONS_NEEDED.md"
    for heading in ("## What was found", "## The question", "## Options"):
        assert heading in text
    assert "1. (Recommended) " in text and "\n2. " in text
    assert "No option has been chosen" in text
    assert "failed" in text and "E8" in text


# --- Acceptance 42: snapshot, no network, no stray writes -----------------------------------------
SNAPSHOT_SCRIPT = r"""
import json, os, socket, sys
def no_network(*args, **kwargs):
    raise RuntimeError("network use is not allowed")
socket.socket = no_network
socket.create_connection = no_network
sys.path.insert(0, sys.argv[1])
out = sys.argv[2]
import mc_standard
assert os.path.dirname(os.path.dirname(os.path.abspath(mc_standard.__file__))) == os.path.abspath(sys.argv[1])
fields = dict(check_type="tool_check", plain_question="Known average?", randomised="made-up data", kept="nothing",
    estimand="an average", run_count={"mode": "pilot_fixed", "pilot_size": 20, "target_error": 0.05},
    max_failed_share=0.0, master_seed=1, generator_card=None, learning_window=None, sealed_dates=[],
    uses_blocks=False, chunk_length=None, comparison_lengths=None, realism_limits=None, stretch_length=None,
    uses_opened_test_data=False, price_free=False, actor="agent_unattended")
plan = mc_standard.RunPlan(**fields)
guard = mc_standard.RunGuard(plan, [], out_dir=out)
def rep(rng, k):
    return float(rng.standard_normal())
result = mc_standard.pilot_then_fixed(rep, master_seed=1, pilot_size=20, target_error=0.05, confidence=0.95,
    workers=1, max_failed_share=0.0, guard=guard)
report = mc_standard.Report(plan, guard, title="Snapshot run")
report.record_run(result.pilot); report.record_run(result.final)
report.add_number("average", result.estimate)
path = report.save(out)
outcome = mc_standard.check_results(path)
assert outcome.passed, outcome.failures
print("ok")
"""


def test_works_from_copied_snapshot_without_network_or_stray_writes(tmp_path):
    snapshot = tmp_path / "_code"
    shutil.copytree(PACKAGE, snapshot / "mc_standard",
                    ignore=shutil.ignore_patterns("__pycache__", "tests", "audit", "*.md", ".pytest_cache"))
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out"
    script = tmp_path / "go.py"
    script.write_text(SNAPSHOT_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": ""}
    before = {p for p in snapshot.rglob("*")}
    run = subprocess.run([sys.executable, str(script), str(snapshot), str(out)], capture_output=True,
                         text=True, cwd=work, env=env)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "ok"
    assert {p for p in snapshot.rglob("*")} == before
    assert list(work.iterdir()) == []
    assert sorted(p.name for p in out.iterdir()) == ["report.txt", "result.json"]


def test_package_has_no_machine_paths_prompts_or_network():
    pattern_targets = ["C:\\", "D:\\", "/Users/", "trading_data", "input(", "socket", "urllib", "requests"]
    skip = {"tests", "audit", "__pycache__"}
    for path in PACKAGE.rglob("*.py"):
        if skip.intersection(path.relative_to(PACKAGE).parts):
            continue
        text = path.read_text(encoding="utf-8")
        for target in pattern_targets:
            assert target not in text, (path.name, target)


def test_strategy_names_absent_from_package():
    names = ("numerai", "F1", "F2", "F3_", "F4", "F5", "momentum", "tfg", "jp225", "ftmo")
    skip = {"tests", "audit", "__pycache__"}
    for path in PACKAGE.rglob("*.py"):
        if skip.intersection(path.relative_to(PACKAGE).parts):
            continue
        text = path.read_text(encoding="utf-8")
        for name in names:
            import re
            assert not re.search(rf"\b{name}\b", text, re.I if name.islower() else 0), (path.name, name)


def test_tail_index_does_not_depend_on_the_size_of_the_numbers():
    """Found 2026-11-21: scipy's GEV fit stalled on returns near 0.005 (shape ~0.77 for normal and t(3) alike).
    The shape is scale-free, so hourly-sized returns must give the same answer as the same returns times 200."""
    rng = np.random.default_rng(0)
    stat = tail_index(24, 0.95)
    for x in (rng.standard_normal(8760), rng.standard_t(3, 8760)):
        small, big = stat.function(x * 0.005), stat.function(x)
        assert small["xi"] == pytest.approx(big["xi"], abs=1e-3)
    normal = stat.function(rng.standard_normal(8760) * 0.005)
    assert normal["xi"] < 0.1                                    # no heavy tail claimed for normal returns
    heavy = stat.function(rng.standard_t(3, 8760) * 0.005)
    assert 2.0 < heavy["value"] < 6.0                            # t(3): a tail index near 3
