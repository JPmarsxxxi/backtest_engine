"""Random numbers: one master seed, an independent stream per repetition, replay of any one.

Each stream comes from numpy's SeedSequence with its position in a tree mixed into the
seed, as numpy's "Parallel Applications" page describes. So a repetition's numbers depend
only on (master seed, namespace, k), which is why worker count cannot change results and
why a run can be extended or a single repetition replayed.
"""
from __future__ import annotations

import hashlib
import math
import random as _stdlib_random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

from .errors import Estimate, mean_error, runs_for_mean
from .failures import CheckFailure, RepetitionFailed
from .plan import RunGuard

PILOT = "pilot"
FINAL = "final"
_BATCH = 256


def _namespace_key(namespace: str) -> int:
    return int.from_bytes(hashlib.sha256(namespace.encode("utf-8")).digest()[:8], "big")


def stream(master_seed: int, namespace: str, k: int) -> np.random.Generator:
    """The generator for repetition k. Same inputs, same numbers, on any worker."""
    sequence = np.random.SeedSequence(entropy=master_seed, spawn_key=(_namespace_key(namespace), k))
    return np.random.Generator(np.random.PCG64(sequence))


def replay_key(master_seed: int, namespace: str, k: int) -> dict:
    """Everything needed to rebuild repetition k's stream."""
    return {"master_seed": master_seed, "namespace": namespace, "k": k}


def _one(fn: Callable, master_seed: int, namespace: str, k: int):
    rng = stream(master_seed, namespace, k)
    start_state = rng.bit_generator.state
    try:
        value = np.asarray(fn(rng, k), dtype=float)
    except RepetitionFailed as exc:
        return k, None, {"reason": exc.message, "rule_id": exc.rule_id, "found": repr(exc.found)}, start_state
    except Exception as exc:  # A crash is a failed repetition, kept with its reason (E8).
        return k, None, {"reason": f"{type(exc).__name__}: {exc}", "rule_id": "E8", "found": ""}, start_state
    if not np.all(np.isfinite(value)):
        return k, None, {"reason": "infinite or NaN result", "rule_id": "E8", "found": repr(value.tolist())}, start_state
    return k, value, None, rng.bit_generator.state


@dataclass
class RepetitionRun:
    """What a run produced. `values` holds only successful repetitions, in order of k."""

    master_seed: int
    namespace: str
    planned: int
    start: int
    values: np.ndarray
    kept: list[int]
    failures: list[dict]
    end_state: dict | None

    @property
    def completed(self) -> int:
        return len(self.kept)

    @property
    def failed(self) -> int:
        return len(self.failures)

    @property
    def attempted(self) -> int:
        return self.completed + self.failed

    def replay_info(self) -> dict:
        return {"scheme": "SeedSequence(master_seed, spawn_key=(sha256(namespace)[:8], k)) with PCG64",
                "master_seed": self.master_seed, "namespace": self.namespace,
                "first_k": self.start, "last_k": self.start + self.attempted - 1,
                "end_state": _jsonable_state(self.end_state)}


def _jsonable_state(state: dict | None) -> dict | None:
    if state is None:
        return None
    return {"bit_generator": state["bit_generator"],
            "state": str(state["state"]["state"]), "inc": str(state["state"]["inc"]),
            "has_uint32": int(state["has_uint32"]), "uinteger": int(state["uinteger"])}


def run_repetitions(fn: Callable, *, master_seed: int, namespace: str, count: int, workers: int,
                    max_failed_share: float, guard: RunGuard | None, start: int = 0) -> RepetitionRun:
    """Run fn(rng, k) for each k. Failed repetitions are kept with a reason and replay state.

    Repetitions go in fixed batches, so where a run stops never depends on worker count.
    If failures can no longer stay under the maximum share, the run stops (E8). A guard
    holding a human override for E8 lets it continue, and the override is recorded.
    fn must be picklable when workers is above 1.
    """
    if count < 0 or workers < 1:
        raise CheckFailure("E3", "Run count and workers are impossible.", (count, workers),
                           "count >= 0, workers >= 1")
    if max_failed_share is None or not 0 <= max_failed_share <= 1:
        raise CheckFailure("Q7", "max_failed_share must be stated.", max_failed_share, "0 to 1")
    allowed = math.floor(max_failed_share * count + 1e-9)
    worker = partial(_one, fn, master_seed, namespace)
    values: list[np.ndarray] = []
    kept: list[int] = []
    failures: list[dict] = []
    end_state = None
    breach_recorded = False
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for first in range(start, start + count, _BATCH):
            batch = range(first, min(first + _BATCH, start + count))
            chunksize = max(1, len(batch) // (workers * 4))
            results = pool.map(worker, batch, chunksize=chunksize) if pool else map(worker, batch)
            for k, value, failure, state in results:
                if failure is None:
                    values.append(value)
                    kept.append(k)
                    end_state = state
                else:
                    failures.append({**failure, "replay": replay_key(master_seed, namespace, k),
                                     "start_state": _jsonable_state(state)})
            if len(failures) > allowed and not breach_recorded:
                failure = CheckFailure(
                    "E8", "Failed repetitions are above the plan's maximum share.",
                    {"failed": len(failures), "planned": count, "first_reasons":
                     [f["reason"] for f in failures[:5]], "replay": [f["replay"] for f in failures[:5]]},
                    f"at most {allowed} of {count} ({max_failed_share:.2%})")
                failure.failures = failures  # Saved with reasons and replay state, even on stop.
                if guard is None:
                    raise failure
                guard.enforce(failure)
                breach_recorded = True
    finally:
        if pool:
            pool.shutdown()
    stacked = np.array(values, dtype=float) if values else np.empty((0,), dtype=float)
    return RepetitionRun(master_seed, namespace, count, start, stacked, kept, failures, end_state)


def replay(fn: Callable, *, master_seed: int, namespace: str, k: int) -> np.ndarray:
    """Rerun repetition k alone. It reproduces the saved value exactly (C1)."""
    return np.asarray(fn(stream(master_seed, namespace, k), k), dtype=float)


def check_routine_keeps_stream(routine: Callable) -> None:
    """Morris's check: call a routine twice and compare generator state (C4).

    `routine(rng)` is called twice on one generator. State must move on between calls and
    the second call's output must not simply repeat the first's. Numpy's and Python's
    global generators must also be left alone.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(0)))
    global_before = np.random.get_state()
    stdlib_before = _stdlib_random.getstate()
    first_out = np.asarray(routine(rng), dtype=float)
    after_first = rng.bit_generator.state
    second_out = np.asarray(routine(rng), dtype=float)
    after_second = rng.bit_generator.state
    if not _same_global(global_before, np.random.get_state()) or stdlib_before != _stdlib_random.getstate():
        raise CheckFailure("C4", "A routine changed a global random generator.", "global state changed",
                           "only the generator passed in is used")
    if after_first == after_second:
        raise CheckFailure("C4", "Generator state did not move on between two calls.",
                           "state after call 2 equals state after call 1", "state moves on")
    if first_out.shape == second_out.shape and np.array_equal(first_out, second_out):
        raise CheckFailure("C4", "Two calls gave identical output, so the routine probably reseeds.",
                           first_out.tolist()[:5], "different output on each call")


def _same_global(left: tuple, right: tuple) -> bool:
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and tuple(left[2:]) == tuple(right[2:])


@dataclass
class PilotFixedResult:
    pilot: RepetitionRun
    final: RepetitionRun
    final_count: int
    estimate: Estimate


def final_estimate(run: RepetitionRun, *, confidence: float) -> Estimate:
    """The final average. A pilot run is refused, because pilot runs set the count only (N2)."""
    if run.namespace == PILOT:
        raise CheckFailure("N2", "A pilot run was offered as a final estimate.", run.namespace, FINAL)
    return mean_error(run.values, sampling="plain", confidence=confidence)


def pilot_then_fixed(fn: Callable, *, master_seed: int, pilot_size: int, target_error: float,
                     confidence: float, workers: int, max_failed_share: float,
                     guard: RunGuard | None) -> PilotFixedResult:
    """A pilot sets the count; separate streams make the estimate (N2).

    fn must return one number. Pilot failures count against the same maximum share, so a
    broken method is caught before the long run starts.
    """
    pilot = run_repetitions(fn, master_seed=master_seed, namespace=PILOT, count=pilot_size,
                            workers=workers, max_failed_share=max_failed_share, guard=guard)
    if pilot.completed < 2:
        raise CheckFailure("E3", "Too few pilot runs finished to set a count.", pilot.completed, ">= 2")
    count = runs_for_mean(float(np.std(pilot.values, ddof=1)), target_error)
    final = run_repetitions(fn, master_seed=master_seed, namespace=FINAL, count=count,
                            workers=workers, max_failed_share=max_failed_share, guard=guard)
    return PilotFixedResult(pilot, final, count, final_estimate(final, confidence=confidence))
