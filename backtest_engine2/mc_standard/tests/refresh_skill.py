"""Rewrite SKILL.md's rule table and `source:` line numbers from the code.

    python -m mc_standard.tests.refresh_skill

Run it after editing check modules. tests/test_skill.py fails if SKILL.md is stale.
"""
from __future__ import annotations

import re
from pathlib import Path

from mc_standard.failures import NEVER_OVERRIDABLE, OVERRIDABLE, RULES

PACKAGE = Path(__file__).resolve().parents[1]
SKILL = PACKAGE / "SKILL.md"
SOURCE = re.compile(r"`source: mc_standard/([\w/]+\.py):(\d+)` \(`([^`]+)`\)")
TABLE = re.compile(r"(<!-- RULE TABLE:[^\n]*-->\n).*?(<!-- END RULE TABLE -->)", re.S)


def rule_table() -> str:
    lines = ["| Rule | What the error means | Can a human override it? | What to do next |", "|---|---|---|---|"]
    for rule_id in sorted(RULES, key=lambda r: (r[0], int(r[1:]))):
        info = RULES[rule_id]
        can = "Never" if rule_id in NEVER_OVERRIDABLE else "Yes" if rule_id in OVERRIDABLE else "No: fix it"
        lines.append(f"| {rule_id} | {info.title} | {can} | {' '.join(info.next_steps)} |")
    return "\n".join(lines) + "\n"


def defines(line: str, symbol: str) -> bool:
    """True when the line defines exactly `symbol`: `def replay` must not match `def replay_key`."""
    return re.match(re.escape(symbol) + r"(?![\w])", line.lstrip()) is not None


def _line_of(relative: str, symbol: str) -> int:
    source = (PACKAGE / relative).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(source, 1):
        if defines(line, symbol):
            return number
    raise LookupError(f"{symbol} not found in {relative}")


def refreshed(text: str) -> str:
    text = TABLE.sub(lambda m: m.group(1) + rule_table() + m.group(2), text)
    return SOURCE.sub(lambda m: f"`source: mc_standard/{m.group(1)}:{_line_of(m.group(1), m.group(3))}` (`{m.group(3)}`)", text)


if __name__ == "__main__":
    SKILL.write_text(refreshed(SKILL.read_text(encoding="utf-8")), encoding="utf-8")
    print("SKILL.md refreshed")
