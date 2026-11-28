"""The old Monte Carlo package for the audit only: the read-only copy in old_simulation/ (SPEC_ENGINE Part D).

`backtest/simulation` was removed from the engine on 2026-11-21. The audit still runs the old code, so this module
registers the copy under its old import name `backtest.simulation` in the current process (the copied files import
each other by that name and stay byte-identical to what the audit hashed). Importing this module installs it; the
adapters, structure checks, run_audit, run_old_tests (as a pytest plugin: `-p mc_standard.audit.old_code`) and
mc_generators.compare_old do so. Live code never imports this.

    python -m mc_standard.audit.old_code check     every copied file's sha256 = HASHES.json = the audit baseline
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path

COPY = Path(__file__).resolve().parent / "old_simulation"
NAME = "backtest.simulation"
BASELINE = Path(__file__).resolve().parent / "baseline_hashes.json"


def install():
    """Register the copy as `backtest.simulation` (idempotent). Returns the module."""
    mod = sys.modules.get(NAME)
    if mod is not None:
        if Path(getattr(mod, "__file__", "")).resolve().parent != COPY:
            raise ImportError(f"{NAME} is already loaded from {mod.__file__}, not the audit copy")
        return mod
    backtest = importlib.import_module("backtest")
    spec = importlib.util.spec_from_file_location(NAME, COPY / "__init__.py", submodule_search_locations=[str(COPY)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(NAME, None)
        raise
    backtest.simulation = mod
    return mod


def check() -> dict:
    """Each copied file against HASHES.json and the audit's baseline (repo:backtest/simulation/<file>)."""
    recorded = json.loads((COPY / "HASHES.json").read_text(encoding="utf-8"))["sha256"]
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    want = {k.split("/")[-1]: v for k, v in base.items() if k.startswith("repo:backtest/simulation/")}
    got = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(COPY.glob("*.py"))}
    return {"files": len(got), "match_recorded": got == recorded, "match_audit_baseline": got == want,
            "differ": sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}


install()

if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    r = check()
    print(json.dumps(r, indent=1))
    raise SystemExit(0 if r["match_recorded"] and r["match_audit_baseline"] else 1)
