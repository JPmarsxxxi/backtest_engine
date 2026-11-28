"""Known-answer tables for AUDIT.md, built only from saved results (SPEC 5.7 item 3, acceptance 26).

    python -m mc_standard.audit.build_report <results_dir> <out.md>

A result counts only if every planned repetition completed and the run met the precision target.
Anything else is "inconclusive", with the reason, whatever the gate's outcome says: a run where every
repetition failed has n = 1, and its interval is wide enough to look like a pass.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

FAMILIES = ("tidy", "fat_tails", "slow_signals", "few_assets", "linked_assets")


def load(results: Path) -> dict[str, dict]:
    return {row["task"]: row for row in (json.loads(p.read_text(encoding="utf-8")) for p in results.glob("*__*.json"))}


def verdict(gate: dict, task: dict) -> tuple[str, str]:
    """(outcome to show, reason when inconclusive)."""
    if "crashed" in task:
        return "inconclusive", f"crashed: {task['crashed'][:120]}"
    failed = gate.get("failed_repetitions", task.get("failed", 0)) or 0
    if failed:
        first = gate.get("first_failure") or task.get("first_failure") or "no reason saved"
        return "inconclusive", f"{failed} repetitions failed; first: {first[:110]}"
    if not gate.get("full_precision", False):
        return "reduced precision", f"reduced precision, n = {gate['n']} is below the {gate['measure']} target"
    return gate["outcome"], ""


def cell(gate: dict, task: dict) -> str:
    shown, _ = verdict(gate, task)
    if shown == "inconclusive":
        return "inconclusive"
    numbers = f"{100 * gate['rate']:.1f}% ({100 * gate['lower']:.1f}-{100 * gate['upper']:.1f})"
    if shown == "reduced precision":
        return f"{numbers}, reduced precision"
    return f"{shown} {numbers}"


def family_table(rows: dict[str, dict], names: list[str], task_id: Callable[[str, str], str],
                 notes: list[str]) -> str:
    text = "| Method | " + " | ".join(FAMILIES) + " |\n|---|" + "---|" * len(FAMILIES) + "\n"
    for name in names:
        cells = []
        for family in FAMILIES:
            key = task_id(name, family)
            task = rows.get(key)
            if task is None:
                cells.append("missing")
                notes.append(f"`{key}`: no saved result")
                continue
            cells.append(cell(task, task))
            _, reason = verdict(task, task)
            if reason:
                notes.append(f"`{key}`: {reason}")
        text += f"| `{name}` | " + " | ".join(cells) + " |\n"
    return text


def names_under(rows: dict[str, dict], prefix: str) -> list[str]:
    return sorted({task.split("/")[1] for task in rows if task.startswith(prefix + "/")})


def build(rows: dict[str, dict]) -> str:
    notes: list[str] = []
    hashes = Counter(r.get("code_hash") for r in rows.values())
    seeds = Counter(r.get("seed") for r in rows.values())
    out = [f"Tasks: {len(rows)}. Seed: {', '.join(str(s) for s in seeds)}. Code hash: "
           + ", ".join(f"`{h}` ({n} tasks)" for h, n in hashes.items()) + ".\n",
           "Each cell: outcome, rate, exact 99% interval. False alarms are judged against 5% and coverage against 95%. "
           "Power has no pass mark and is reported only.\n"]
    for prefix, title in (("generator", "Old generators as a luck test's null, on price paths"),
                          ("null", "signal_eval nulls and tests, on panels")):
        names = names_under(rows, prefix)
        for measure, label in (("false_alarm", "false alarms with no true edge"), ("power", "power with a planted edge")):
            table = family_table(rows, names, lambda n, f, p=prefix, m=measure: f"{p}/{n}/{f}/{m}", notes)
            out.append(f"#### {title}: {label}\n\n{table}")
    for version in ("no_edge", "planted"):
        table = family_table(rows, names_under(rows, "interval"), lambda n, f, v=version: f"interval/{n}/{f}/{v}", notes)
        out.append(f"#### Interval coverage, {version.replace('_', ' ')} (nominal 95%)\n\n{table}")
    for kind in ("power_curve", "run_until_converged"):
        table = family_table(rows, [kind], lambda n, f: f"stop_rule/{n}/{f}", notes)
        lines = []
        for family in FAMILIES:
            task = rows.get(f"stop_rule/{kind}/{family}", {})
            bits = {k: task[k] for k in ("true_power", "mean_reps", "true_mean_sharpe", "true_mean_sharpe_se",
                                         "mean_paths", "converged_share") if k in task}
            if bits:
                lines.append(f"- {family}: " + ", ".join(f"{k} {v:.4g}" for k, v in bits.items()))
        out.append(f"#### Stop rule `{kind}`: coverage of the true value (nominal 95%)\n\n{table}\n" + "\n".join(lines) + "\n")
    table = "| Task | Measure | Result |\n|---|---|---|\n"
    for task_id in sorted(t for t in rows if t.startswith(("selftest/", "validator/"))):
        task = rows[task_id]
        gates = {"": task} if "outcome" in task else {k: v for k, v in task.items() if isinstance(v, dict)}
        for sub, gate in gates.items():
            label = task_id + ("/" + sub if sub else "")
            table += f"| `{label}` | {gate['measure']} | {cell(gate, task)} |\n"
            _, reason = verdict(gate, task)
            if reason:
                notes.append(f"`{label}`: {reason}")
    out.append("#### Self-tests and validators\n\n" + table)
    out.append("#### Inconclusive or reduced-precision results and why\n\n"
               + ("\n".join(f"- {n}" for n in notes) if notes else "None.") + "\n")
    return "\n".join(out)


SIGNAL_EVAL_MODULES = ("harness", "makers", "power", "selftests", "validator")
_OWN = ("inside backtest/simulation", "inside signal_eval/simulation")


def caller_table(callers: list[dict], public: list[str]) -> str:
    """Per public name: caller lines outside the old package, by kind, with up to three non-test examples."""
    import re
    kinds = ("engine or routine code", "research notebook or example", "doc", "old test (backtest)",
             "old test (signal_eval or routine)")
    text = "| Name | Engine or routine code | Notebooks and examples | Docs | Old tests | Examples (file:line) |\n|---|---|---|---|---|---|\n"
    targets = [(n, re.compile(rf"\b{re.escape(n)}\b")) for n in public]
    targets += [(f"signal_eval.simulation.{m}", re.compile(rf"simulation\.{m}\b|simulation import .*\b{m}\b|\bmk\.|from \.{m}\b"
                                                            if m == "makers" else rf"simulation\.{m}\b|simulation import .*\b{m}\b"))
                for m in SIGNAL_EVAL_MODULES]
    for name, pattern in targets:
        hits = [c for c in callers if c["kind"] not in _OWN and pattern.search(c["text"])]
        count = Counter(c["kind"] for c in hits)
        examples = [f"`{c['file']}:{c['line']}`" for c in hits if not c["kind"].startswith("old test")][:3]
        tests = count[kinds[3]] + count[kinds[4]]
        text += (f"| `{name}` | {count[kinds[0]]} | {count[kinds[1]]} | {count[kinds[2]]} | {tests} | "
                 f"{', '.join(examples) or 'none'} |\n")
    return text + "\n" + engine_caller_list(callers)


def engine_caller_list(callers: list[dict]) -> str:
    """Every engine or routine caller line in full: these are the ones a switch to the new code must change.
    Notebooks, docs and old tests stay as counts above; every line of theirs is in connection_callers.json."""
    rows = sorted((c for c in callers if c["kind"] == "engine or routine code"), key=lambda c: (c["file"], c["line"]))
    text = (f"**Every engine or routine caller line ({len(rows)}), with its code.** Notebook, doc and old-test lines are "
            "listed by file and line in the appendix at the end.\n\n| File:line | Code |\n|---|---|\n")
    for c in rows:
        code = c["text"].strip().replace("|", "\\|")[:140]
        text += f"| `{c['file']}:{c['line']}` | `{code}` |\n"
    return text


INDEX_HEADING = "## Appendix: every caller line"
INDEX_KINDS = ("engine or routine code", "research notebook or example", "doc", "old test (backtest)",
               "old test (signal_eval or routine)")


def full_caller_index(callers: list[dict]) -> str:
    """Every caller line outside the old packages, by kind and file, so the map itself has file and line
    for each one (acceptance 24). Each line reads `- `file`: 12, 40, 88`."""
    text = (f"{INDEX_HEADING}\n\nEvery line the caller scan found outside the old packages, by kind and file. "
            "The code of each line is in `audit/results/connection_callers.json`.\n")
    for kind in INDEX_KINDS:
        by_file: dict[str, list[int]] = {}
        for c in callers:
            if c["kind"] == kind:
                by_file.setdefault(c["file"], []).append(c["line"])
        total = sum(len(v) for v in by_file.values())
        text += f"\n### {kind[0].upper() + kind[1:]} ({total} lines in {len(by_file)} files)\n\n"
        text += "\n".join(f"- `{f}`: {', '.join(str(n) for n in sorted(set(lines)))}"
                          for f, lines in sorted(by_file.items())) + "\n"
    return text


def main(argv: list[str]) -> int:
    results = Path(argv[0])
    rows = load(results)
    text = build(rows)
    callers_path = results / "connection_callers.json"
    if callers_path.exists():
        import ast
        init = Path(__file__).resolve().parent / "old_simulation" / "__init__.py"   # the audit's read-only copy
        public = []
        for node in ast.walk(ast.parse(init.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
                public = sorted(ast.literal_eval(node.value))
        callers = json.loads(callers_path.read_text(encoding="utf-8"))
        table = caller_table(callers, public)
        index = full_caller_index(callers)
    else:
        table = "Caller scan not run."
        index = ""
    if len(argv) > 2:  # Fill the hand-written template, so AUDIT.md always carries the saved numbers.
        from ..provenance import code_hash
        old = json.loads((results / "old_tests.json").read_text(encoding="utf-8"))
        current = code_hash()
        saved = Counter(r.get("code_hash") for r in rows.values())
        if set(saved) == {current}:
            stamp = "Saved code hash matches the current code."
        else:
            older = sum(n for h, n in saved.items() if h != current)
            stamp = (f"{saved.get(current, 0)} tasks carry the current code hash; {older} carry an earlier one. "
                     "Before relying on the earlier ones, check that no changed file is used by them (see Setup).")
        text = text.replace("Tasks:", f"{stamp}\n\nTasks:", 1)
        filled = Path(argv[2]).read_text(encoding="utf-8")
        for marker, value in (("<!-- KNOWN_ANSWER_TABLES -->", text), ("<!-- CALLER_TABLE -->", table),
                              ("<!-- OLD_TESTS_BACKTEST -->", old["backtest/simulation"]["summary"]),
                              ("<!-- OLD_TESTS_SIGNAL_EVAL -->", old["signal_eval/tests"]["summary"])):
            assert marker in filled, marker
            filled = filled.replace(marker, value)
        text = filled
    else:
        text += "\n#### Callers of each old public name\n\n" + table
    if index:
        text = text.rstrip("\n") + "\n\n" + index
    Path(argv[1]).write_text(text, encoding="utf-8")
    print(f"{len(rows)} tasks written to {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
