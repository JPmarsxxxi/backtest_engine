"""Run the old code's own tests from a temporary copy, so nothing original can be written to. The old engine
package's tests come from the audit's read-only copy (old_simulation/, loaded under its old name by old_code.py,
SPEC_ENGINE Part D); the live `backtest/simulation` is gone.

    python -m mc_standard.audit.run_old_tests <out.json>

The access guard loads into pytest as a plugin, so a test reaching for real data is refused and logged.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINE2 = Path(__file__).resolve().parents[2]
REPO = ENGINE2.parent
ROUTINE = REPO.parent / "backtest-routine"
_IGNORE = shutil.ignore_patterns("__pycache__", "runs", "*.pyc", "data", "notebooks", "*.sqlite")


def _pytest(cwd: Path, target: list[str], extra_path: list[Path], extra_args: tuple = ()) -> dict:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join(str(p) for p in [*extra_path, ENGINE2]), "TMP": str(cwd), "TEMP": str(cwd)}
    run = subprocess.run([sys.executable, "-m", "pytest", *target, "-q", "-p", "no:cacheprovider", "-p",
                          "mc_standard.audit.access_guard", *extra_args, "--tb=line", "--no-header"], cwd=cwd, env=env,
                         capture_output=True, text=True, timeout=3000)
    tail = run.stdout.strip().splitlines()[-25:]
    summary = next((line for line in reversed(tail) if re.search(r"\d+ (passed|failed|error)", line)), "no summary")
    return {"command": f"python -m pytest {' '.join(target)} -q", "exit_code": run.returncode, "summary": summary,
            "failures": [line[:220] for line in tail if line.startswith(("FAILED", "ERROR"))]}


def main(argv: list[str]) -> int:
    out: dict = {}
    with tempfile.TemporaryDirectory(prefix="mc_old_tests_") as folder:
        root = Path(folder)
        shutil.copytree(REPO / "backtest", root / "backtest", ignore=_IGNORE)
        target_engine2 = root / "backtest_engine2"
        target_engine2.mkdir()
        shutil.copytree(ENGINE2 / "signal_eval", target_engine2 / "signal_eval", ignore=_IGNORE)
        for script in ENGINE2.glob("*.py"):
            if "seal" not in script.name.lower():  # A sealed-test script is neither needed nor copied.
                shutil.copy2(script, target_engine2 / script.name)
        old = root / "old_simulation"                    # the audit's read-only copy, outside any package
        shutil.copytree(Path(__file__).resolve().parent / "old_simulation", old, ignore=_IGNORE)
        out["backtest/simulation"] = _pytest(root, ["old_simulation"], [root], ("--import-mode=importlib", "-p",
                                                                                 "mc_standard.audit.old_code"))
        out["signal_eval/tests"] = _pytest(target_engine2, ["signal_eval/tests"], [root, target_engine2])
    Path(argv[0]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
