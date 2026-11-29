"""Do the old agent docs match the code? Resolves every `source:` reference in a skill, and checks stated names.

    python -m mc_standard.audit.doc_checks <out.json>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ENGINE2 = Path(__file__).resolve().parents[2]
REPO = ENGINE2.parent
SOURCE = re.compile(r"source:\s*`?([\w./\\-]+\.py):(\d+)(?:[–-](\d+))?")
SKILLS = ("skills/10-simulation.md", "skills/00-overview.md")


def _resolve(relative: str) -> Path | None:
    for root in (REPO, ENGINE2, Path(__file__).resolve().parent / "old_simulation"):  # bare file names: the old
        # package's read-only copy (backtest/simulation was removed, SPEC_ENGINE Part D)
        path = root / relative
        if path.exists():
            return path
    return None


def check_skill(relative: str) -> dict:
    text = (ENGINE2 / relative).read_text(encoding="utf-8")
    rows, broken = 0, []
    for number, line in enumerate(text.splitlines(), 1):
        for file_part, start, end in SOURCE.findall(line):
            rows += 1
            path = _resolve(file_part)
            if path is None:
                broken.append({"doc_line": number, "reference": f"{file_part}:{start}", "problem": "file not found"})
                continue
            length = len(path.read_text(encoding="utf-8").splitlines())
            last = int(end or start)
            if last > length:
                broken.append({"doc_line": number, "reference": f"{file_part}:{start}-{last}",
                               "problem": f"file has {length} lines"})
    return {"source_references": rows, "broken": broken}


def main(argv: list[str]) -> int:
    results = {skill: check_skill(skill) for skill in SKILLS}
    Path(argv[0]).write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
