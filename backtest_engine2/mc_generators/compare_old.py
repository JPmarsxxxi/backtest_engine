"""Old generators against new ones on the same known-answer families (SPEC 5.5, acceptance 12).

    python -B -m mc_generators.compare_old run   <old_results_dir> <workers>
    python -B -m mc_generators.compare_old table <old_results_dir> <new_results_dir> <COMPARISON.md>

`run` reruns the old generators (and signal_eval's two resampling nulls on panels) through the audit's own
adapters (`mc_standard.audit.adapters`), which install the audit's access guard on import and load the old engine
package from the audit's read-only copy (`mc_standard/audit/old_simulation`, via `old_code`; the live
`backtest/simulation` was removed on 2026-11-21, SPEC_ENGINE Part D). Old code is
imported read-only: `-B` stops bytecode writes, and none of these adapters writes a file (the old
`PathTensorCache` is not used), so no temporary copy is needed; the hash check confirms nothing changed.
Same seed (20261109) and namespaces as the audit and the new battery, so every row sees the same made-up
data. Only the luck-test battery is run, not the whole audit.

`table` writes COMPARISON.md: per family and measure, old against new, with exact 99% intervals, failed
repetitions, and both code hashes. Each old row is also checked against the audit's saved result.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SEED = 20261109
FAMILIES = ("tidy", "fat_tails", "slow_signals", "few_assets", "linked_assets")
MEASURES = ("false_alarm", "power")
OLD_PANEL_NULLS = ("block_resampled_null", "shuffled_null")
AUDIT_RESULTS = Path(__file__).resolve().parent.parent / "mc_standard" / "audit" / "results"


def _old_tasks():
    from mc_standard.audit import adapters as A  # Installs the audit's access guard.
    for name in A.GENERATORS:
        yield f"old_path/{name}", A.GeneratorNull(name), "price_path"
    for name in OLD_PANEL_NULLS:
        yield f"old_panel/{name}", getattr(A, name), "panel"


def run(out: Path, workers: int) -> None:
    os.environ.setdefault("MC_AUDIT_ACCESS_LOG", str(out / "_access_log.txt"))
    from mc_standard.known_answers.battery import RUNS_POWER, RUNS_RATE, measure_false_alarm, measure_power
    from mc_standard.provenance import code_hash
    out.mkdir(parents=True, exist_ok=True)
    for prefix, method, kind in _old_tasks():
        for case in FAMILIES:
            for measure in MEASURES:
                target = out / f"{prefix.replace('/', '__')}__{case}__{measure}.json"
                if target.exists():
                    continue
                fn, runs = (measure_false_alarm, RUNS_RATE) if measure == "false_alarm" else (measure_power, RUNS_POWER)
                result = fn(method, case, kind, runs=runs, master_seed=SEED, workers=workers).to_dict()
                body = {"task": f"{prefix}/{case}/{measure}", "kind": kind, "seed": SEED,
                        "mc_standard_code_hash": code_hash(), **result}
                target.write_text(json.dumps(body, indent=1), encoding="utf-8")
                print(f"done {body['task']}: {result['outcome']} {result['rate']:.3f}", flush=True)


# ------------------------------------------------------------------------------------------ table
def _cell(r: dict | None) -> str:
    if r is None:
        return "not run"
    if not r.get("full_precision") or r.get("n", 0) <= 1:
        why = r.get("first_failure") or "below the precision target"
        return f"inconclusive ({r.get('failed_repetitions', '?')} failed: {str(why)[:70]})"
    label = r["outcome"] if r["measure"] != "power" else "reported"
    failed = f", {r['failed_repetitions']} failed" if r.get("failed_repetitions") else ""
    return f"{label} {r['rate']:.1%} ({r['lower']:.1%}-{r['upper']:.1%}{failed})"


def _audit_value(prefix: str, name: str, case: str, measure: str) -> dict | None:
    stem = "generator" if prefix == "old_path" else "null"
    for candidate in (AUDIT_RESULTS / f"{stem}__{name}__{case}__{measure}.json",
                      AUDIT_RESULTS / f"{stem}__{name}__panel__{case}__{measure}.json"):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


def table(old_dir: Path, new_dir: Path, target: Path) -> None:
    from .provenance import code_hash
    from .known_answers.battery import PANEL_GENERATORS, PATH_GENERATORS
    from .known_answers.run_record import NOT_RUN
    old, new = {}, {}
    for f in old_dir.glob("old_*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        old[r["task"]] = r
    for f in new_dir.glob("battery__*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        new[r["task"]] = r
    new_hashes = sorted({r["code_hash"] for r in new.values()})
    old_hashes = sorted({r["mc_standard_code_hash"] for r in old.values()})
    lines = ["# Old and new generators as a luck test's null", "",
             "Built by `python -B -m mc_generators.compare_old table` from saved results. Every row ran on the same "
             f"made-up data (seed {SEED}, mc_standard's families and namespaces). False alarms are judged against 5% "
             "and power is reported only, each with its exact 99% interval (mc_standard's gate). A result is "
             "inconclusive when repetitions failed (for new generators, usually a refused fit) or precision fell short; "
             "it is never shown as a pass.", "",
             f"New code hash (mc_generators): {', '.join('`' + h + '`' for h in new_hashes) or 'none'}. "
             f"Old reruns' mc_standard code hash: {', '.join('`' + h + '`' for h in old_hashes) or 'none'}.", ""]
    mismatches = []
    for kind, new_names, old_prefix, old_names in (
            ("price_path", PATH_GENERATORS, "old_path", _old_names("old_path", old)),
            ("panel", PANEL_GENERATORS, "old_panel", _old_names("old_panel", old))):
        for measure in MEASURES:
            title = "false alarms with no true edge" if measure == "false_alarm" else "power with a planted edge"
            lines += [f"## {kind.replace('_', ' ')}: {title}", "", "| Generator | " + " | ".join(FAMILIES) + " |",
                      "|---|" + "---|" * len(FAMILIES)]
            for name in old_names:
                cells = []
                for case in FAMILIES:
                    r = old.get(f"{old_prefix}/{name}/{case}/{measure}")
                    saved = _audit_value(old_prefix, name, case, measure)
                    if r and saved and (r["events"], r["n"]) != (saved["events"], saved["n"]):
                        mismatches.append(f"{name}/{case}/{measure}: rerun {r['events']}/{r['n']}, audit "
                                          f"{saved['events']}/{saved['n']}")
                    cells.append(_cell(r))
                lines.append(f"| old `{name}` | " + " | ".join(cells) + " |")
            for name in new_names:
                cells = []
                for case in FAMILIES:
                    if (name, case) in NOT_RUN:
                        cells.append(f"not run: {NOT_RUN[(name, case)][:60]}")
                        continue
                    cells.append(_cell(new.get(f"battery/{name}/{kind}/{case}/{measure}")))
                lines.append(f"| **new `{name}`** | " + " | ".join(cells) + " |")
            lines.append("")
    from .known_answers.build_record import _load, families_section
    lines += ["## New families and graded strengths (selection/SPEC.md S12)", "",
              "S12 runs the Tier 1 (new) generators on the new families; the old generators were not rerun there, "
              "so these rows have no old counterpart. The same tables are in `known_answers/RECORD.md`.", ""]
    lines += families_section(_load(new_dir))[2:]
    lines += ["## Reproduction of the audit", "",
              ("Every old rerun matched the audit's saved counts exactly." if not mismatches and old else
               "Old reruns that differ from the audit's saved counts: " + "; ".join(mismatches) if mismatches else
               "No old reruns were found, so nothing could be compared with the audit."), ""]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target} ({len(old)} old rows, {len(new)} new rows; code hash now {code_hash()[:12]})")


def _old_names(prefix: str, old: dict) -> list[str]:
    return sorted({k.split("/")[1] for k in old if k.startswith(prefix + "/")})


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "run":
        run(Path(argv[1]).resolve(), int(argv[2]))
        return 0
    if len(argv) == 4 and argv[0] == "table":
        table(Path(argv[1]).resolve(), Path(argv[2]).resolve(), Path(argv[3]).resolve())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
