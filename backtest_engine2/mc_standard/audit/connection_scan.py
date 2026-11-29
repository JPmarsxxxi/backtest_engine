"""Find every caller of the old Monte Carlo code, with file and line (acceptance 24).

    python -m mc_standard.audit.connection_scan <repo_root> <routine_root> <out.json>

Reads text only. Skips this build, the data junction, routine run folders and build copies.
Files named as sealed are never opened. Their names are listed so the map can say what it did not read.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from . import access_guard

NAMES = ("PathGenerator", "panel_from_returns", "GaussianGenerator", "SobolGaussianGenerator", "PermutationGenerator",
         "HistoricalReplayGenerator", "BlockBootstrapGenerator", "GarchGenerator", "MultivariateGenerator",
         "SobolMultivariateGenerator", "JumpOverlayAdapter", "AntitheticAdapter", "LambertWTailAdapter",
         "MonteCarloEngine", "MonteCarloResult", "GeneratorValidator", "ValidationResult", "DEFAULT_THRESHOLDS",
         "run_until_converged", "AdaptiveResult", "ProbeBattery", "FingerprintCache", "select_generators",
         "BatchDataView", "BatchResult", "run_batch", "PathTensorCache", "score_montecarlo")
PATTERN = re.compile(
    r"backtest\.simulation|signal_eval\.simulation|from \.simulation|from \.\.?simulation|simulation import"
    r"|\b(" + "|".join(NAMES) + r")\b|\bfingerprint\(|mk\.(pure_noise|planted|block_resampled|shuffled|leak|group_factor)\b"
    r"|fit_answer_weights|power_curve|quick_series|quick_card")
SKIP_DIRS = {".git", "__pycache__", "mc_standard", "build", "dist", "data", "runs", "backtest.egg-info", ".ipynb_checkpoints"}
SUFFIXES = {".py", ".md", ".ipynb", ".ps1", ".txt", ".toml", ".json", ".cmd"}
_MAX_SIZE = 8_000_000
def is_sealed_file(path: Path) -> bool:
    return access_guard.is_denied(path)  # Covers sealed-looking names as well as real-data locations.


def _walk(root: Path, not_read: list[str] | None = None):
    for folder, subdirs, files in os.walk(root):
        subdirs[:] = [d for d in subdirs if d not in SKIP_DIRS and not os.path.isjunction(Path(folder) / d)]
        for name in files:
            path = Path(folder) / name
            if is_sealed_file(path):
                if not_read is not None:
                    not_read.append(str(path))
                continue
            if path.suffix in SUFFIXES and path.stat().st_size <= _MAX_SIZE:
                yield path


NEW_MC = re.compile(r"mc_generators|\bmce\b|mce\.|mc_engine\(|MonteCarloEngine\.(from_frozen|train_returns)")


def _classify(relative: str) -> str:
    rel = relative.replace("\\", "/")
    if "backtest/engine/batch" in rel:
        return "kept fast path, moved to backtest/engine/batch.py"
    if "/mc_generators/" in rel or rel.startswith("routine:_prepared/_code/mc_generators"):
        return "new Monte Carlo (mc_generators), not the old code"
    if rel.startswith("repo:backtest/simulation/") and rel.endswith("_test.py"):
        return "old test (backtest)"
    if rel.startswith("repo:backtest/simulation/"):
        return "inside backtest/simulation"
    if rel.startswith("repo:backtest_engine2/signal_eval/simulation/"):
        return "inside signal_eval/simulation"
    if rel.startswith("repo:backtest_engine2/signal_eval/tests/") or rel.startswith("routine:tests/"):
        return "old test (signal_eval or routine)"
    if rel.endswith((".md", ".txt")):
        return "doc"
    if "/notebooks/" in rel or rel.endswith(".ipynb") or "tfg_cell" in rel or rel.startswith("repo:examples/"):
        return "research notebook or example"
    return "engine or routine code"


def scan(repo: Path, routine: Path, not_read: list[str] | None = None) -> list[dict]:
    rows = []
    for prefix, root in (("repo", repo), ("routine", routine)):
        for path in _walk(root, not_read):
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            relative = f"{prefix}:{path.relative_to(root).as_posix()}"
            for number, line in enumerate(lines, 1):
                if PATTERN.search(line):
                    kind = _classify(relative)
                    if NEW_MC.search(line) and "backtest.simulation" not in line and kind != "doc":
                        kind = "new Monte Carlo (mc_generators), not the old code"
                    rows.append({"file": relative, "line": number, "kind": kind, "text": line.strip()[:160]})
    return rows


def main(argv: list[str]) -> int:
    not_read: list[str] = []
    rows = scan(Path(argv[0]), Path(argv[1]), not_read)
    Path(argv[2]).write_text(json.dumps(rows, indent=0), encoding="utf-8")
    Path(argv[2]).with_name("connection_not_read.json").write_text(json.dumps(not_read, indent=0), encoding="utf-8")
    print(f"{len(rows)} lines in {len({r['file'] for r in rows})} files; {len(not_read)} sealed files not opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
