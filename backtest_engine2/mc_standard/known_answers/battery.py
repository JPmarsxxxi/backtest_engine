"""Measure a method on known-answer data: false alarms, power, coverage and bias, with error.

Each measure is scored by the gate. Any method, old or new, plugs in through one of two
shapes, so nothing here depends on how a method works.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

from ..errors import bias_error
from ..gate import GateResult, certify, gate_rate
from ..rng import run_repetitions
from .makers import CASES, make

ALPHA = 0.05
NOMINAL_COVERAGE = 0.95
RUNS_RATE = 1900   # SE of 0.5 points at 5% or 95% (SPEC 5.5).
RUNS_POWER = 2500  # SE of at most 1 point at the worst case (SPEC 5.5).


@dataclass(frozen=True)
class Measured:
    gate: GateResult
    failed: int
    bias: dict | None = None
    first_failure: str | None = None

    def to_dict(self) -> dict:
        return {**self.gate.to_dict(), "failed_repetitions": self.failed, "bias": self.bias,
                "first_failure": self.first_failure}


def _test_repetition(method: Callable, case: str, version: str, kind: str, rng, k: int) -> float:
    return float(method(make(case, version, kind, rng), rng))


def _interval_repetition(method: Callable, case: str, version: str, kind: str, rng, k: int):
    data = make(case, version, kind, rng)
    estimate, lower, upper = method(data, rng)
    return [float(estimate), float(lower <= data.true_edge <= upper), float(data.true_edge)]


def _first_reason(run) -> str | None:
    return run.failures[0]["reason"][:300] if run.failures else None


def _namespace(*parts: str) -> str:
    return "/".join(parts)


def measure_false_alarm(method: Callable, case: str, kind: str, *, runs: int = RUNS_RATE,
                        master_seed: int, workers: int) -> Measured:
    """How often a test says "edge" when the truth is no edge. Failed runs are not false alarms,
    and they are reported beside the rate."""
    run = run_repetitions(partial(_test_repetition, method, case, "no_edge", kind), master_seed=master_seed,
                          namespace=_namespace("false_alarm", kind, case), count=runs, workers=workers,
                          max_failed_share=1.0, guard=None)
    events = int(np.sum(run.values <= ALPHA)) if run.completed else 0
    return Measured(gate_rate(events, max(run.completed, 1), measure="false_alarm", nominal=ALPHA), run.failed,
                    first_failure=_first_reason(run))


def measure_power(method: Callable, case: str, kind: str, *, runs: int = RUNS_POWER,
                  master_seed: int, workers: int) -> Measured:
    """How often a test finds the planted edge."""
    run = run_repetitions(partial(_test_repetition, method, case, "planted", kind), master_seed=master_seed,
                          namespace=_namespace("power", kind, case), count=runs, workers=workers,
                          max_failed_share=1.0, guard=None)
    events = int(np.sum(run.values <= ALPHA)) if run.completed else 0
    return Measured(gate_rate(events, max(run.completed, 1), measure="power", nominal=None), run.failed,
                    first_failure=_first_reason(run))


def measure_coverage(method: Callable, case: str, kind: str, version: str, *, runs: int = RUNS_RATE,
                     master_seed: int, workers: int) -> Measured:
    """How often a 95% interval contains the truth, and the estimate's bias."""
    run = run_repetitions(partial(_interval_repetition, method, case, version, kind), master_seed=master_seed,
                          namespace=_namespace("coverage", kind, case, version), count=runs, workers=workers,
                          max_failed_share=1.0, guard=None)
    if not run.completed:
        return Measured(gate_rate(0, 1, measure="coverage", nominal=NOMINAL_COVERAGE), run.failed,
                        first_failure=_first_reason(run))
    covered = int(np.sum(run.values[:, 1]))
    bias = bias_error(run.values[:, 0], truth=float(run.values[0, 2]), confidence=0.95)
    return Measured(gate_rate(covered, run.completed, measure="coverage", nominal=NOMINAL_COVERAGE),
                    run.failed, bias.to_dict(), _first_reason(run))


def battery_null(method: Callable, name: str, kind: str, *, master_seed: int, workers: int,
                 cases=CASES, runs: int = RUNS_RATE, power_runs: int = RUNS_POWER) -> dict:
    """False alarms and power by data case, with a gate record."""
    alarms = {case: measure_false_alarm(method, case, kind, runs=runs, master_seed=master_seed,
                                        workers=workers) for case in cases}
    power = {case: measure_power(method, case, kind, runs=power_runs, master_seed=master_seed,
                                 workers=workers) for case in cases}
    record = certify(name, "false_alarm", {case: m.gate for case, m in alarms.items()}, seed=master_seed)
    record["kind"] = kind
    record["power"] = {case: m.to_dict() for case, m in power.items()}
    record["failed_repetitions"] = {case: m.failed for case, m in alarms.items()}
    return record


def battery_interval(method: Callable, name: str, kind: str, *, master_seed: int, workers: int,
                     cases=CASES, runs: int = RUNS_RATE) -> dict:
    """Coverage and bias by data case, on both versions, with a gate record on the planted one."""
    planted = {case: measure_coverage(method, case, kind, "planted", runs=runs, master_seed=master_seed,
                                      workers=workers) for case in cases}
    no_edge = {case: measure_coverage(method, case, kind, "no_edge", runs=runs, master_seed=master_seed,
                                      workers=workers) for case in cases}
    record = certify(name, "coverage", {case: m.gate for case, m in planted.items()}, seed=master_seed)
    record["kind"] = kind
    record["planted"] = {case: m.to_dict() for case, m in planted.items()}
    record["no_edge"] = {case: m.to_dict() for case, m in no_edge.items()}
    return record
