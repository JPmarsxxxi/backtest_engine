"""Run the known-answer record (SPEC 5.3), resumably, one JSON file per task.

    python -m mc_generators.known_answers.run_record project <results_dir> <workers> [task_prefix]
    python -m mc_generators.known_answers.run_record run     <results_dir> <workers> [task_prefix]

Run from `backtest_engine2`. Finished tasks are skipped, so a stopped run resumes. A task that raises is
written as `<task>.error.json` with its reason and is retried on the next run; nothing false is saved.
The projection times two repetitions of every battery task and scales to the full counts; any task over
the 8-hour limit (read per test) is listed so it is not run locally.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np

from mc_standard import rate_interval, stream
from mc_standard.known_answers.battery import RUNS_POWER, RUNS_RATE, measure_false_alarm, measure_power
from mc_standard.known_answers.makers import CASES

from ..claims import CLAIMS
from ..provenance import code_hash
from . import families, laws, linked_assets, recovery
from .battery import PANEL_GENERATORS, PATH_GENERATORS, NewGeneratorNull
from .common import fit, garch_path, spec_for
from .keeps_breaks import _engle_paths, measure_claim

SEED = 20261109       # The audit's seed, so battery data pair row by row with the old generators'.
RECORD_SEED = 20261114
LIMIT_HOURS = 8.0
CLAIM_SEEDS = 20

# Every battery cell runs. dcc x linked_assets was once skipped on a cost argument (eq. 33 on 200 assets); a
# timed trial showed each repetition is refused at once in the per-asset GARCH step on this featureless family
# (as garch's own cells are), so the expensive steps are never reached. See BUILD_LOG, second /verify fixes.
NOT_RUN: dict = {}


# ------------------------------------------------------------------------------------------ tasks
def _claims_task(workers):
    rows = []
    for claim in CLAIMS:
        held, details = 0, []
        for seed in range(CLAIM_SEEDS):
            try:
                results = measure_claim(claim, master_seed=RECORD_SEED + seed, size=40)
                ok = all(r["holds"] for r in results)
            except Exception as exc:  # A refusal on every dataset counts as not holding, with its reason.
                ok, results = False, [{"error": f"{type(exc).__name__}: {exc}"[:300]}]
            held += ok
            if seed == 0:
                details = results
        rows.append({"claim": claim.claim_id, "text": claim.text, "measures": list(claim.measures),
                     "held": held, "seeds": CLAIM_SEEDS,
                     "share_holding": rate_interval(held, CLAIM_SEEDS, confidence=0.99).to_dict(),
                     "first_seed_detail": _jsonable(details)})
    return {"claims": rows, "size_per_measure": 40}


def _burn_in_task(name, workers):
    rng = stream(RECORD_SEED, f"burn_in/{name}", 0)
    if name == "garch":
        data = garch_path(rng, 2500, omega=0.01, alpha=0.05, beta=0.94) * 0.01
    else:
        data = _engle_paths(rng, 2000, 0.5 + 0.4 * np.cos(2 * np.pi * np.arange(2000) / 200))
    out = {}
    for burn in (100, 1000):
        fitted = fit(spec_for(name, burn_in=burn), data)
        checked = fitted.with_burn_in_check(master_seed=RECORD_SEED, n_paths=RUNS_RATE, n_steps=250)
        out[f"burn_in={burn}"] = {"check": checked.fit_record["burn_in_check"], "card_known_bias": checked.card.known_bias,
                                  "card_discretization": checked.card.discretization}
    return {"data": "made-up GARCH (persistence 0.99)" if name == "garch" else "Engle sine design, 2,000 rows",
            "results": out}


def _battery_task(generator, kind, case, measure, workers, runs=None):
    method = NewGeneratorNull(generator)
    if measure == "false_alarm":
        m = measure_false_alarm(method, case, kind, runs=runs or RUNS_RATE, master_seed=SEED, workers=workers)
    else:
        m = measure_power(method, case, kind, runs=runs or RUNS_POWER, master_seed=SEED, workers=workers)
    return {"generator": generator, "kind": kind, "case": case, "measure": measure, **m.to_dict()}


def _family_task(generator, kind, family, strength, measure, workers, runs=None):
    """selection/SPEC.md S12: one generator on one new family at one strength, at the record's precision."""
    full = RUNS_RATE if measure == "false_alarm" else RUNS_POWER
    m = families.measure(NewGeneratorNull(generator), family, strength, kind, measure, runs=runs or full,
                         master_seed=SEED, workers=workers)
    return {"generator": generator, "kind": kind, "family": family, "strength": strength,
            "strength_name": families.FAMILIES[family]["strength"], "measure": measure, **m.to_dict()}


def tasks() -> dict:
    out = {"claims": _claims_task}
    for name, fn in laws.CHECKS.items():
        out[f"laws/{name}"] = lambda w, fn=fn: {"checks": fn(runs=laws.RUNS, workers=w, seed=RECORD_SEED)}
    for name, fn in recovery.TASKS.items():
        out[f"recovery/{name}"] = lambda w, fn=fn: fn(runs=recovery.RUNS, workers=w, seed=RECORD_SEED)
    out["linked_assets_investigation"] = lambda w: linked_assets.investigate(runs=RUNS_RATE, workers=w, seed=SEED)
    for name in ("garch", "dcc"):
        out[f"burn_in/{name}"] = partial(_burn_in_task, name)
    for generators, kind in ((PATH_GENERATORS, "price_path"), (PANEL_GENERATORS, "panel")):
        for g in generators:
            for case in CASES:
                for measure in ("false_alarm", "power"):
                    if (g, case) in NOT_RUN:
                        continue
                    out[f"battery/{g}/{kind}/{case}/{measure}"] = partial(_battery_task, g, kind, case, measure)
    for family, kind, strength in families.cells():
        out[f"family_magnitudes/{kind}/{family}@{strength}"] = (
            lambda w, f=family, k=kind, st=strength: families.magnitudes(f, st, k, runs=families.MAGNITUDE_RUNS,
                                                                        master_seed=RECORD_SEED, workers=w))
        for g in (PATH_GENERATORS if kind == "price_path" else PANEL_GENERATORS):
            for measure in ("false_alarm", "power"):
                out[f"families/{g}/{kind}/{family}@{strength}/{measure}"] = partial(
                    _family_task, g, kind, family, strength, measure)
    return out


# ------------------------------------------------------------------------------------------ running
def _jsonable(value):
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _path(results: Path, task_id: str) -> Path:
    return results / (task_id.replace("/", "__") + ".json")


def project(results: Path, workers: int, prefix: str = "battery/") -> dict:
    rows = {}
    for task_id, fn in tasks().items():
        if not task_id.startswith(prefix) or not task_id.startswith(("battery/", "families/"))                 or _path(results, task_id).exists():
            continue
        _, g, kind, case, measure = task_id.split("/")
        start = time.time()
        if task_id.startswith("battery/"):
            _battery_task(g, kind, case, measure, 1, runs=2)
        else:
            family, strength = case.split("@")
            _family_task(g, kind, family, type(families.FAMILIES[family]["strengths"][0])(strength), measure, 1,
                         runs=2)
        per_run = (time.time() - start) / 2
        full = RUNS_RATE if measure == "false_alarm" else RUNS_POWER
        rows[task_id] = per_run * full / workers / 3600
        print(f"{task_id:60s} {per_run:7.2f} s/run -> {rows[task_id]:6.2f} h on {workers} workers", flush=True)
    summary = {"workers": workers, "projected_hours": float(sum(rows.values())),
               "longest_task_hours": float(max(rows.values(), default=0.0)), "limit_hours": LIMIT_HOURS,
               "over_limit": sorted(t for t, h in rows.items() if h > LIMIT_HOURS), "tasks": rows,
               "not_run": {f"{g}/{c}": why for (g, c), why in NOT_RUN.items()}}
    results.mkdir(parents=True, exist_ok=True)
    name = "_projection.json" if prefix == "battery/" else f"_projection_{prefix.strip('/').replace('/', '_')}.json"
    (results / name).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"projected {summary['projected_hours']:.2f} hours on {workers} workers; longest "
          f"{summary['longest_task_hours']:.2f} h; over the limit: {summary['over_limit']}")
    return summary


def run(results: Path, workers: int, prefix: str = "") -> None:
    results.mkdir(parents=True, exist_ok=True)
    projection = results / "_projection.json"
    over = set(json.loads(projection.read_text())["over_limit"]) if projection.exists() else set()
    for task_id, fn in tasks().items():
        target = _path(results, task_id)
        if not task_id.startswith(prefix) or target.exists() or task_id in over:
            continue
        start = time.time()
        print(f"start {task_id}", flush=True)
        try:
            body = fn(workers)
        except Exception as exc:
            _path(results, task_id + ".error").write_text(json.dumps(
                {"task": task_id, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()},
                indent=1), encoding="utf-8")
            print(f"ERROR {task_id}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            continue
        error_file = _path(results, task_id + ".error")
        if error_file.exists():
            error_file.unlink()
        body = {"task": task_id, "seconds": round(time.time() - start, 1), "code_hash": code_hash(),
                "workers": workers, **_jsonable(body)}
        target.write_text(json.dumps(body, indent=1), encoding="utf-8")
        print(f"done  {task_id} in {body['seconds']} s", flush=True)
    print("record run complete", flush=True)


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4) or argv[0] not in ("project", "run"):
        print(__doc__)
        return 2
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    results, workers = Path(argv[1]).resolve(), int(argv[2])
    if argv[0] == "project":
        project(results, workers, argv[3] if len(argv) == 4 else "battery/")
    else:
        run(results, workers, argv[3] if len(argv) == 4 else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
