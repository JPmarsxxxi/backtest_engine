"""Regenerate SKILL.md's refusal table from base.REFUSALS and its source line numbers from the code:
python -m mc_generators.tests.refresh_skill"""
from __future__ import annotations

import re
from pathlib import Path

from mc_generators.base import REFUSALS

SKILL = Path(__file__).resolve().parent.parent / "SKILL.md"
START = "<!-- REFUSAL TABLE: generated from base.REFUSALS by tests/refresh_skill.py -->"
END = "<!-- END REFUSAL TABLE -->"
REFERENCE = re.compile(r"source: (mc_generators/[\w/]+\.py):(\d+)` \(`([^`]+)`\)")


def table() -> str:
    rows = ["| Code | What it means | What to do next |", "|---|---|---|"]
    rows += [f"| {code} | {title} | {' '.join(steps)} |" for code, (title, steps) in REFUSALS.items()]
    return "\n".join(rows)


def _line_of(path: str, definition: str) -> int:
    lines = (SKILL.parent.parent / path).read_text(encoding="utf-8").splitlines()
    return next(i + 1 for i, line in enumerate(lines) if line.lstrip().startswith(definition))


def refreshed(text: str) -> str:
    text = re.sub(re.escape(START) + r".*?" + re.escape(END), START + "\n" + table() + "\n" + END, text, flags=re.S)
    return REFERENCE.sub(lambda m: f"source: {m.group(1)}:{_line_of(m.group(1), m.group(3))}` (`{m.group(3)}`)",
                         text)


if __name__ == "__main__":
    SKILL.write_text(refreshed(SKILL.read_text(encoding="utf-8")), encoding="utf-8")
