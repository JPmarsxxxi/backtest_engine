"""Known-answer results for the old code, resumable, with a timed trial before the full run.

    python -m mc_standard.audit.run_audit project <results_dir> <workers>
    python -m mc_standard.audit.run_audit run     <results_dir> <workers>

Each task writes one JSON file, so a rerun skips finished work. Results depend only on the seed and
the code hash, not on worker count.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import sys
import tempfile
import time
from concurrent.futures.process import BrokenProcessPool

if len(sys.argv) == 4:  # Before the adapters load, so each process's guard logs to this run's folder.
    os.environ.setdefault("MC_AUDIT_ACCESS_LOG", os.path.join(os.path.abspath(sys.argv[2]), "_access_log.txt"))
    os.makedirs(os.path.abspath(sys.argv[2]), exist_ok=True)
from functools import partial
from pathlib import Path

import numpy as np

from . import adapters as A
from ..gate import gate_rate
from ..known_answers.battery import (RUNS_POWER, RUNS_RATE, measure_coverage, measure_false_alarm, measure_power)
from ..known_answers.makers import CASES
from ..provenance import code_hash
from ..rng import run_repetitions

SEED = 20261109
PATH = "price_path"
PANEL = "panel"
_LIMIT_HOURS = 8.0
_PANEL_NULLS = {"block_resampled_null": A.block_resampled_null, "shuffled_null": A.shuffled_null,
                "nw_t_test": A.nw_t_test, "naive_t_test": A.naive_t_test, "fixed_b_test": A.fixed_b_test,
                "signflip_test": A.signflip_test}
SELFTESTS = ("A1", "A2", "A3", "A5", "A6", "A7")


def _run(fn, namespace: str, runs: int, workers: int):
    return run_repetitions(fn, master_seed=SEED, namespace=namespace, count=runs, workers=workers,
                           max_failed_share=1.0, guard=None)


def _summary(run) -> dict:
    return {"runs": run.planned, "completed": run.completed, "failed": run.failed,
            "first_failure": run.failures[0]["reason"][:300] if run.failures else None}


def _rate(events: float, n: int, measure: str, nominal: float | None) -> dict:
    return gate_rate(int(events), max(int(n), 1), measure=measure, nominal=nominal).to_dict()


def false_alarm_task(method, case, kind, runs, workers):
    return measure_false_alarm(method, case, kind, runs=runs, master_seed=SEED, workers=workers).to_dict()


def power_task(method, case, kind, runs, workers):
    return measure_power(method, case, kind, runs=runs, master_seed=SEED, workers=workers).to_dict()


def coverage_task(method, case, kind, version, runs, workers):
    return measure_coverage(method, case, kind, version, runs=runs, master_seed=SEED, workers=workers).to_dict()


def nw_coverage_task(case, version, runs, workers):
    truth = 0.0
    truth_se = 0.0
    if version == "planted":
        spread = _run(partial(A.rank_ic_truth_repetition, case, version), f"truth/{case}", 4000 if runs >= RUNS_RATE else 20, workers)
        truth, truth_se = float(spread.values.mean()), float(spread.values.std(ddof=1) / np.sqrt(spread.completed))
    run = _run(partial(A.nw_interval_repetition, case, version, truth, 1.96), f"nw_coverage/{case}/{version}", runs, workers)
    return {**_rate(np.sum(run.values), run.completed, "coverage", 0.95), "truth": truth, "truth_se": truth_se, **_summary(run)}


def selftest_task(name, runs, workers):
    run = _run(partial(A.selftest_repetition, name), f"selftest/{name}", runs, workers)
    return {**_rate(np.sum(run.values), run.completed, "power", None), **_summary(run)}


def noise_coverage_task(runs, workers):
    run = _run(A.noise_coverage_repetition, "noise_coverage", runs, workers)
    # se_mult 2.0 has normal coverage 95.45%, the nominal this self-test implies.
    return {**_rate(np.sum(run.values), run.completed, "coverage", 0.9545), **_summary(run)}


def overlap_task(runs, workers):
    run = _run(A.overlap_repetition, "overlap", runs, workers)
    out = {**_summary(run)}
    columns = [f"{tag}/{m}" for tag in ("a_fresh_signal", "b_persistent_signal") for m in A.OVERLAP_MEASURES]
    for i, column in enumerate(columns):
        out[column] = _rate(np.sum(run.values[:, i]), run.completed, "false_alarm", 0.05)
    return out


def old_validator_task(case, runs, workers):
    from . import old_code  # noqa: F401  (backtest.simulation = the audit's read-only copy)
    from backtest.simulation import DEFAULT_THRESHOLDS
    run = _run(partial(A.old_validator_repetition, case), f"old_validator/{case}", runs, workers)
    out = {"correct_generator_passes": _rate(np.sum(run.values[:, 0]), run.completed, "power", None),
           "gaussian_generator_passes": _rate(np.sum(run.values[:, 1]), run.completed, "power", None), **_summary(run)}
    for i, name in enumerate(DEFAULT_THRESHOLDS):
        out[f"correct_passes/{name}"] = _rate(np.sum(run.values[:, 2 + i]), run.completed, "power", None)
    return out


def score_validator_task(runs, workers):
    run = _run(A.score_validator_repetition, "score_validator", runs, workers)
    return {"same_maker_trusted": _rate(np.sum(run.values[:, 0]), run.completed, "power", None),
            "wrong_overlap_trusted": _rate(np.sum(run.values[:, 1]), run.completed, "power", None), **_summary(run)}


def power_curve_task(case, runs, workers):
    truth_runs = 20000 if runs >= RUNS_RATE else 20
    truth_run = _run(partial(A.power_truth_repetition, case), f"power_truth/{case}", truth_runs, workers)
    truth = float(truth_run.values.mean())
    run = _run(partial(A.power_curve_repetition, case, truth), f"power_curve/{case}", runs, workers)
    return {**_rate(np.sum(run.values[:, 0]), run.completed, "coverage", 0.95), "true_power": truth,
            "mean_reps": float(np.mean(run.values[:, 1])), **_summary(run)}


def adaptive_task(case, runs, workers):
    truth_runs = 40000 if runs >= RUNS_RATE else 20
    truth_run = _run(partial(A.sharpe_truth_repetition, case), f"sharpe_truth/{case}", truth_runs, workers)
    truth = float(truth_run.values.mean())
    run = _run(partial(A.run_until_converged_repetition, case, truth), f"adaptive/{case}", runs, workers)
    return {**_rate(np.sum(run.values[:, 0]), run.completed, "coverage", 0.95), "true_mean_sharpe": truth,
            "true_mean_sharpe_se": float(truth_run.values.std(ddof=1) / np.sqrt(truth_run.completed)),
            "mean_paths": float(np.mean(run.values[:, 1])), "converged_share": float(np.mean(run.values[:, 2])),
            **_summary(run)}


def tasks() -> dict[str, tuple]:
    table: dict[str, tuple] = {}
    for name in A.GENERATORS:
        method = A.GeneratorNull(name)
        for case in CASES:
            table[f"generator/{name}/{case}/false_alarm"] = (partial(false_alarm_task, method, case, PATH), RUNS_RATE)
            table[f"generator/{name}/{case}/power"] = (partial(power_task, method, case, PATH), RUNS_POWER)
    for name, method in _PANEL_NULLS.items():
        for case in CASES:
            table[f"null/{name}/{case}/false_alarm"] = (partial(false_alarm_task, method, case, PANEL), RUNS_RATE)
            table[f"null/{name}/{case}/power"] = (partial(power_task, method, case, PANEL), RUNS_POWER)
    for label, length in (("fit_heuristic", None), ("length_12", 12)):
        method = A.BlockBootstrapInterval(length)
        for case in CASES:
            for version in ("no_edge", "planted"):
                table[f"interval/block_bootstrap_{label}/{case}/{version}"] = (
                    partial(coverage_task, method, case, PATH, version), RUNS_RATE)
    for case in CASES:
        for version in ("no_edge", "planted"):
            table[f"interval/nw_error/{case}/{version}"] = (partial(nw_coverage_task, case, version), RUNS_RATE)
        # Pass rates have no nominal, so they are judged at the power target (2,500), not the rate target.
        table[f"validator/backtest/{case}"] = (partial(old_validator_task, case), RUNS_POWER)
        table[f"stop_rule/power_curve/{case}"] = (partial(power_curve_task, case), RUNS_RATE)
        table[f"stop_rule/run_until_converged/{case}"] = (partial(adaptive_task, case), RUNS_RATE)
    for name in SELFTESTS:
        table[f"selftest/{name}"] = (partial(selftest_task, name), RUNS_POWER)
    table["selftest/A1_coverage"] = (noise_coverage_task, RUNS_RATE)
    table["selftest/A4_overlap"] = (overlap_task, RUNS_RATE)
    table["validator/signal_eval"] = (score_validator_task, RUNS_POWER)
    return table


def _path(results: Path, task_id: str) -> Path:
    return results / (task_id.replace("/", "__") + ".json")


def project(results: Path, workers: int) -> dict:
    """Time a short trial of every task, then project the full run. Decides local or Kaggle (SPEC 5.7)."""
    rows = {}
    for task_id, (fn, full) in tasks().items():
        start = time.perf_counter()
        trial = 3
        try:
            fn(trial, 1)
            per_run = (time.perf_counter() - start) / trial
        except Exception as exc:  # Recorded as a finding; the full run marks it inconclusive.
            per_run = 0.0
            print(f"trial failed: {task_id}: {type(exc).__name__}: {exc}")
        rows[task_id] = per_run * full / workers / 3600
    total = float(sum(rows.values()))
    longest = max(rows.values())
    summary = {"workers": workers, "projected_hours": total, "longest_test_hours": longest, "limit_hours": _LIMIT_HOURS,
               "local": longest <= _LIMIT_HOURS,  # SPEC 5.7 projects "before each test", so the limit is per test.
               "slowest": dict(sorted(rows.items(), key=lambda kv: -kv[1])[:15])}
    results.mkdir(parents=True, exist_ok=True)
    (results / "_projection.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"projected {total:.2f} hours on {workers} workers ({len(rows)} tasks); local: {summary['local']}")
    return summary


def run(results: Path, workers: int) -> None:
    results.mkdir(parents=True, exist_ok=True)
    table = tasks()
    # The longest test goes last, so a stop still leaves every other result in hand.
    ordered = sorted(table.items(), key=lambda item: item[0] == "stop_rule/run_until_converged/slow_signals")
    for number, (task_id, (fn, full)) in enumerate(ordered, 1):
        target = _path(results, task_id)
        if target.exists():
            continue
        start = time.perf_counter()
        try:
            out = fn(full, workers)
        except (BrokenProcessPool, MemoryError, OSError):
            # The machine failed, not the old code. Save nothing, so this is never read as a finding
            # and a resume reruns it.
            print(f"STOPPED at {task_id}: worker processes were lost; not an old-code result", flush=True)
            raise
        except Exception as exc:  # Old code crashing is a finding. It is recorded and never patched.
            out = {"crashed": f"{type(exc).__name__}: {exc}"[:500]}
        out.update(task=task_id, seed=SEED, code_hash=code_hash(), seconds=time.perf_counter() - start)
        target.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print(f"[{number}/{len(table)}] {task_id}: {time.perf_counter() - start:.0f}s", flush=True)
    print("audit complete", flush=True)


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] not in ("project", "run"):
        print(__doc__)
        return 2
    results, workers = Path(argv[1]).resolve(), int(argv[2])
    results.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MC_AUDIT_ACCESS_LOG", str(results / "_access_log.txt"))
    temporary = tempfile.mkdtemp(prefix="mc_audit_")  # signal_eval's harness leaves a temp folder per call.
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = temporary
    tempfile.tempdir = temporary
    if argv[0] == "project":
        project(results, workers)
    else:
        run(results, workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] if len(sys.argv) > 1 else []))
