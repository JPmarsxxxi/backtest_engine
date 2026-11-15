"""The suite's own check (acceptance 18): can it tell a correct tool from a broken one?

    python -m mc_standard.known_answers.controls <out_folder> [workers]

A simple correct method on tidy data must pass. Plain date shuffling on autocorrelated data,
a known flawed method (M3), must fail. If either misbehaves, the suite is wrong and the audit
results could not be trusted, so the audit must not run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..provenance import code_hash
from .battery import RUNS_RATE, measure_false_alarm
from .methods import date_shuffle_test, pooled_ttest

MASTER_SEED = 20261109
KINDS = ("price_path", "panel")


def run_controls(*, workers: int, master_seed: int = MASTER_SEED, runs: int = RUNS_RATE) -> dict:
    """Each control states its expected outcome, so a surprise cannot pass unnoticed."""
    rows = []
    for kind in KINDS:
        for label, method, case, expected in (
                ("correct method on tidy data", date_shuffle_test, "tidy", ("pass",)),
                ("date shuffling on autocorrelated data (flawed, M3)", date_shuffle_test, "slow_signals", ("fail",)),
                ("pooled test on date-linked assets (flawed, H3)", pooled_ttest, "linked_assets", ("fail",))):
            measured = measure_false_alarm(method, case, kind, runs=runs, master_seed=master_seed, workers=workers)
            rows.append({"control": label, "kind": kind, "case": case, "expected": list(expected),
                         "outcome": measured.gate.outcome, "as_expected": measured.gate.outcome in expected,
                         **measured.to_dict()})
    return {"suite_valid": all(r["as_expected"] for r in rows), "seed": master_seed,
            "code_hash": code_hash(), "runs": runs, "controls": rows}


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__)
        return 2
    workers = int(argv[1]) if len(argv) == 2 else 1
    result = run_controls(workers=workers)
    folder = Path(argv[0])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "controls.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for row in result["controls"]:
        print(f"{row['kind']:<10} {row['control']:<52} false alarms {row['rate']:.1%} "
              f"(SE {row['se']:.1%}) -> {row['outcome']}")
    print("SUITE VALID" if result["suite_valid"] else "SUITE INVALID: do not run the audit")
    return 0 if result["suite_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
