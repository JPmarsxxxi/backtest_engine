"""Writing down a stop: DECISIONS_NEEDED.md in the routine's format, and a replayable record.

The writer proposes options and a recommendation. It never picks one; a human does.
"""
from __future__ import annotations

import json
from pathlib import Path

from .failures import RULES, CheckFailure

_STOP_OPTION = "Leave this run stopped and record it as unfinished."
_ERROR_STEPS = ("Investigate the error using stopped_run.json, fix the cause, and rerun from the same plan and seed.",)
_INTERRUPT_STEPS = ("Rerun from the same plan and seed when the machine is free.",)


def _describe(failure: BaseException) -> tuple[list[str], str, tuple[str, ...]]:
    """What-was-found lines, the stop's name, and next steps, for a rule failure or any other stop."""
    if isinstance(failure, CheckFailure):
        found = [f"- Rule: {failure.rule_id}, {RULES[failure.rule_id].title}.",
                 f"- In plain words: {failure.message}",
                 f"- Found: {failure.found!r}",
                 f"- Expected: {failure.expected!r}"]
        return found, f"Rule {failure.rule_id}", tuple(failure.next_steps)
    if isinstance(failure, KeyboardInterrupt):
        return ["- The run was interrupted before it finished. No rule was broken."], "An interruption", _INTERRUPT_STEPS
    found = [f"- The run stopped on an error that is not a rule: {type(failure).__name__}: {failure}",
             "- No result from this run may be used."]
    return found, "An unexpected error", _ERROR_STEPS


def write_decisions_needed(failure: BaseException, out_dir: str | Path) -> Path:
    """Write what was found, the exact question, and numbered options, recommended first."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    found, cause, steps = _describe(failure)
    options = [*steps]
    if _STOP_OPTION not in options:
        options.append(_STOP_OPTION)
    lines = [
        "# Decisions needed",
        "",
        "## What was found",
        "",
        *found,
        "",
        "## The question",
        "",
        f"{cause} stopped this run. Which of the options below should happen next?",
        "",
        "## Options",
        "",
    ]
    lines += [f"{i}. {'(Recommended) ' if i == 1 else ''}{text}" for i, text in enumerate(options, 1)]
    lines += ["", f"Recommendation: option 1. This is a proposal only. No option has been chosen; a human decides.", ""]
    path = folder / "DECISIONS_NEEDED.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_stopped_run(failure: BaseException, plan, out_dir: str | Path) -> Path:
    """Save a stopped run's failure and any failed repetitions, with their replay state."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(failure, CheckFailure):
        described = failure.to_dict()
    else:
        import traceback
        described = {"rule_id": None, "error": f"{type(failure).__name__}: {failure}",
                     "traceback": "".join(traceback.format_exception(failure))}
    record = {"stopped": True, "failure": described, "plan": plan.to_dict(),
              "failed_repetitions": getattr(failure, "failures", [])}
    path = folder / "stopped_run.json"
    path.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return path
