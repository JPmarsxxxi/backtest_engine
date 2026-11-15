"""Acceptance 15: SKILL.md's source references point at existing lines, and its refusal table is current."""
from __future__ import annotations

import re
from pathlib import Path

from .refresh_skill import SKILL, refreshed

ROOT = SKILL.parent.parent
REFERENCE = re.compile(r"source: (mc_generators/[\w/]+\.py):(\d+)` \(`([^`]+)`\)")


def test_every_source_reference_points_at_its_definition():
    text = SKILL.read_text(encoding="utf-8")
    refs = REFERENCE.findall(text)
    assert len(refs) >= 20
    for path, line, definition in refs:
        lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
        assert int(line) <= len(lines), (path, line)
        assert lines[int(line) - 1].lstrip().startswith(definition), (path, line, definition)


def test_refusal_table_is_generated_from_the_code():
    text = SKILL.read_text(encoding="utf-8")
    assert refreshed(text) == text
