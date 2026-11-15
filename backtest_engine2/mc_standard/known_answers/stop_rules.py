"""Evaluate a stop rule on all known-answer families (N8, acceptance 20).

The question: run many datasets, stop by the rule, and report mean plus or minus 1.96 SE.
Does that interval hold the true edge about 95% of the time? The rule's target is set from
a separate calibration of each family, so each family is asked for similar relative precision.
"""
from __future__ import annotations

import json
import math
import sys
from functools import partial

import numpy as np

from ..gate import certify, gate_rate
from ..rng import run_repetitions, stream
from .battery import NOMINAL_COVERAGE, RUNS_RATE
from .makers import CASES, edge_statistic, make

_CALIBRATION_RUNS = 200
_TARGET_RUNS = 30    # The target is the SE a fixed run of this many datasets would reach.
_MAX_FACTOR = 5
_COVERAGE_Z = 1.96


def _one_statistic(case: str, kind: str, version: str, rng) -> float:
    data = make(case, version, kind, rng)
    return edge_statistic(data.signal, data.answer)


def calibrate_target(case: str, kind: str, master_seed: int) -> float:
    rng = stream(master_seed, f"stop_calibration/{kind}/{case}", 0)
    values = [_one_statistic(case, kind, "no_edge", rng) for _ in range(_CALIBRATION_RUNS)]
    return float(np.std(values, ddof=1) / math.sqrt(_TARGET_RUNS))


def _rule_repetition(rule, case: str, kind: str, target_se: float, pilot: int, rng, k: int):
    draw = partial(_one_statistic, case, kind, "planted", rng)
    mean, se, runs = rule(draw, pilot=pilot, target_se=target_se, max_runs=_TARGET_RUNS * _MAX_FACTOR)
    truth = make(case, "planted", kind, stream(0, "truth", 0)).true_edge
    half = _COVERAGE_Z * se
    return [float(mean - half <= truth <= mean + half), float(runs)]


def evaluate_stop_rule(rule, stop_rule_id: str, *, kind: str, pilot: int, master_seed: int,
                       workers: int, runs: int = RUNS_RATE, cases=CASES) -> dict:
    """Coverage by family, scored by the gate. The record is what RunPlan's N8 check reads."""
    results, mean_runs = {}, {}
    for case in cases:
        target = calibrate_target(case, kind, master_seed)
        fn = partial(_rule_repetition, rule, case, kind, target, pilot)
        run = run_repetitions(fn, master_seed=master_seed, namespace=f"stop/{stop_rule_id}/{kind}/{case}",
                              count=runs, workers=workers, max_failed_share=1.0, guard=None)
        covered = int(np.sum(run.values[:, 0]))
        results[case] = gate_rate(covered, run.completed, measure="coverage", nominal=NOMINAL_COVERAGE)
        mean_runs[case] = float(np.mean(run.values[:, 1]))
    record = certify(stop_rule_id, "coverage", results, seed=master_seed)
    record["kind"] = kind
    record["mean_runs_used"] = mean_runs
    return record


def main(argv: list[str]) -> int:
    """python -m mc_standard.known_answers.stop_rules <out_folder> <workers>"""
    from pathlib import Path

    from .methods import running_se_stop

    record = evaluate_stop_rule(running_se_stop, "running_se_pilot_10", kind="panel", pilot=10,
                                master_seed=20261109, workers=int(argv[1]))
    folder = Path(argv[0])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stop_rule_running_se.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for family, result in record["families"].items():
        print(f"{family:<14} coverage {result['rate']:.1%} (SE {result['se']:.1%}) -> {result['outcome']}; "
              f"mean runs {record['mean_runs_used'][family]:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
