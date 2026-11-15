"""Acceptance 1-2: STANDARD.md has every rule of brief sections A-O, each complete."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("**Rule:**", "**Why:**", "**Worked number:**", "**Source:**", "**Enforced:**")


def _brief_rules() -> dict[str, str]:
    text = (ROOT / "BUILD_BRIEF.md").read_text(encoding="utf-8")
    start = text.index("## The standard, as extracted")
    end = text.index("### P. Reference tier")
    found = {}
    pieces = re.split(r"(?m)^- \*\*([A-O]\d+)\.\*\*", text[start:end])
    for rule_id, body in zip(pieces[1::2], pieces[2::2]):
        found[rule_id] = body
    return found


def _standard_entries() -> dict[str, str]:
    text = (ROOT / "STANDARD.md").read_text(encoding="utf-8")
    pieces = re.split(r"(?m)^### ([A-Z]\d+)\. ", text)
    return dict(zip(pieces[1::2], pieces[2::2]))


def test_brief_has_expected_number_of_rules():
    assert len(_brief_rules()) == 94


def test_every_brief_rule_has_an_entry():
    missing = set(_brief_rules()) - set(_standard_entries())
    assert not missing, f"missing: {sorted(missing)}"


def test_every_entry_has_every_part():
    gaps = {rule: [p for p in PARTS if p not in body]
            for rule, body in _standard_entries().items()}
    gaps = {rule: parts for rule, parts in gaps.items() if parts}
    assert not gaps, gaps


def test_every_part_has_text():
    for rule, body in _standard_entries().items():
        for part in PARTS:
            line = next(ln for ln in body.splitlines() if ln.startswith(part))
            assert len(line[len(part):].strip()) > 3, (rule, part)


def test_inferences_stay_labelled():
    entries = _standard_entries()
    for rule, body in _brief_rules().items():
        if "INFERENCE" in body:
            assert "INFERENCE" in entries[rule], rule


def test_section_p_is_reference_and_not_checked_list_present():
    text = (ROOT / "STANDARD.md").read_text(encoding="utf-8")
    assert re.search(r"(?m)^## P\..*reference", text, re.I)
    assert "Section P is reference only" in text
    assert re.search(r"(?m)^## Not checked", text)
    for must in ("Bailey", "Hall and Wilson", "Politis and Romano", "Multi-asset blocks"):
        assert must in text


def test_numpy_documentation_is_cited():
    text = (ROOT / "STANDARD.md").read_text(encoding="utf-8")
    assert "numpy.org/doc/stable/reference/random/parallel.html" in text
