"""Eligible generators from the known-answer record only (selection/SPEC.md S13; no per-run calibration).

source: SPEC S13. A generator is eligible for a present feature if the record's 99% false-alarm interval on that
feature's family, at the nearest graded strength at or above the diagnosed size, is not above 5% (lower end
<= 0.05). Inconclusive cells (refused fits, short precision: `full_precision` false) are not eligible. A cell
whose upper end is below 5% stays eligible, labelled "conservative" with its record power. With several
features present a generator must be eligible on each (A3: interactions are not measured by the record). No
feature present -> the `tidy` family decides. S11 thresholds are measured here too: the smallest strength at
which some generator's interval lies above 5%, read on the diagnose scale through the magnitude calibration.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..known_answers.battery import PANEL_GENERATORS, PATH_GENERATORS
from ..known_answers.families import FAMILIES, FEATURE_OF

ALPHA = 0.05  # source: SPEC S13 (5%).
RECORD = Path(__file__).resolve().parent.parent / "known_answers" / "results"
FAMILY_OF = {feature: family for family, feature in FEATURE_OF.items()}
FEWER_IS_STRONGER = {"few_assets"}  # Fewer assets is the stronger form of that feature.
LAHIRI = ("block_bootstrap", "panel_date_blocks")  # source: Lahiri 1993 via SPEC edge case 10.


def generators_for(kind: str) -> tuple[str, ...]:
    return PATH_GENERATORS if kind == "price_path" else PANEL_GENERATORS


def load_record(results: Path = RECORD) -> dict:
    """Every saved battery, family and magnitude result, by task id. Error files and projections are skipped."""
    out = {}
    for path in sorted(Path(results).glob("*.json")):
        if path.name.startswith("_") or ".error" in path.name:
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        out[body["task"]] = body
    return out


def _strength_key(value) -> str:
    return str(value)


def weakest_first(family: str) -> list:
    """The family's strengths from weakest to strongest. For few assets the list is written as asset counts
    (2, 3, 5, 10) and fewer assets is the stronger form, so it is reversed."""
    strengths = list(FAMILIES[family]["strengths"])
    return strengths[::-1] if FEATURE_OF[family] in FEWER_IS_STRONGER else strengths


def magnitude_scale(record: dict, family: str, kind: str) -> list[tuple[object, float | None]]:
    """(strength, median diagnose magnitude), weakest first."""
    return [(s, (record.get(f"family_magnitudes/{kind}/{family}@{_strength_key(s)}") or {}).get("magnitude_median"))
            for s in weakest_first(family)]


def cell(record: dict, generator: str, kind: str, family: str | None, strength, measure: str) -> dict | None:
    task = (f"battery/{generator}/{kind}/tidy/{measure}" if family is None
            else f"families/{generator}/{kind}/{family}@{_strength_key(strength)}/{measure}")
    return record.get(task)


def thresholds(record: dict, kind: str) -> dict[str, dict]:
    """S11/S12: per feature, the smallest strength at which some generator's false-alarm interval lies above 5%,
    on the diagnose scale. `value` None = not yet measured; +inf = no generator failed at any measured strength
    (so the feature never reaches a size that harms a null in the record)."""
    out = {}
    for feature, family in FAMILY_OF.items():
        if kind not in FAMILIES[family]["kinds"]:
            out[feature] = {"value": None, "reason": f"the record has no {kind} family for {feature}"}
            continue
        scale = dict(magnitude_scale(record, family, kind))
        found, missing = None, []
        for strength in weakest_first(family):
            rows = [cell(record, g, kind, family, strength, "false_alarm") for g in generators_for(kind)]
            if any(r is None for r in rows) or scale[strength] is None:
                missing.append(strength)
                continue
            above = [r["generator"] for r in rows if r["full_precision"] and r["lower"] > ALPHA]
            if above:
                found = {"value": float(scale[strength]), "strength": strength, "generators_above_5pct": above}
                break
        if found is not None:
            out[feature] = found
        elif missing:
            out[feature] = {"value": None, "reason": f"record cells not yet run at strengths {missing}"}
        else:  # Never harmful in the record: a threshold no data reaches (-inf when fewer is stronger).
            out[feature] = {"value": -math.inf if feature in FEWER_IS_STRONGER else math.inf,
                            "reason": "no generator's interval lies above 5% at any strength"}
    return out


def strength_at_or_above(record: dict, feature: str, kind: str, magnitude: float) -> dict:
    """S13: the nearest graded strength at or above the diagnosed size (on the diagnose scale): walking from the
    weakest strength up, the first whose magnitude is at least as strong as the diagnosed one."""
    family = FAMILY_OF[feature]
    scale = [(s, m) for s, m in magnitude_scale(record, family, kind) if m is not None]
    fewer = feature in FEWER_IS_STRONGER
    for strength, m in scale:
        if (m <= magnitude) if fewer else (m >= magnitude):
            return {"strength": strength, "magnitude_at_strength": m}
    strongest = scale[-1] if scale else (None, None)
    return {"strength": None, "magnitude_at_strength": strongest[1],
            "reason": "the diagnosed size is beyond the record's strongest graded strength, so no record cell "
                      "covers it"}


def _row(r: dict | None, power: dict | None) -> dict | None:
    if r is None:
        return None
    keep = ("task", "rate", "lower", "upper", "n", "failed_repetitions", "full_precision", "outcome")
    return {**{k: r.get(k) for k in keep},
            "power": None if power is None else {k: power.get(k) for k in ("rate", "lower", "upper", "n")}}


def judge(r: dict | None, power: dict | None) -> tuple[bool, str]:
    if r is None:
        return False, "no record cell"
    if not r.get("full_precision"):
        return False, f"inconclusive: {r.get('failed_repetitions')} refused or failed repetitions (short precision)"
    if r["lower"] > ALPHA:
        return False, f"false alarms above 5% (99% interval {r['lower']:.3f} to {r['upper']:.3f})"
    if r["upper"] < ALPHA:
        p = "unknown" if power is None else f"{power['rate']:.3f}"
        return True, f"conservative, low power: false alarms below 5% (upper {r['upper']:.3f}); record power {p}"
    return True, f"false alarms consistent with 5% (99% interval {r['lower']:.3f} to {r['upper']:.3f})"


def eligible(features: dict, record: dict, kind: str) -> dict:
    """`features` is diagnose()['features']. Returns, per generator, eligible yes/no with the record rows used,
    plus the features that decided it. Undecided features (present None) block every generator, with reasons."""
    present = {f: v for f, v in features.items() if v.get("present") is True}
    undecided = {f: v.get("reason") or v.get("status") for f, v in features.items() if v.get("present") is None}
    out = {"kind": kind, "present": sorted(present), "undecided": undecided,
           "interactions_note": "A3: interactions between features are not measured by the record; a generator "
                                "must be eligible on each present feature separately", "generators": {}}
    for g in generators_for(kind):
        rows, ok, reasons = {}, not undecided, []
        if undecided:
            reasons.append(f"undecided features: {sorted(undecided)}")
        checks = [(f, FAMILY_OF.get(f), features[f]["magnitude"]) for f in present] or [("tidy", None, None)]
        for feature, family, magnitude in checks:
            if feature == "long_memory" and g in LAHIRI and family is None:
                rows[feature], good, why = None, False, "Lahiri 1993: block methods cannot fix long memory"
            elif family is None and feature != "tidy":
                rows[feature], good, why = None, False, f"the record has no family for {feature}"
            else:
                strength = None
                if family is not None:
                    at = strength_at_or_above(record, feature, kind, magnitude)
                    strength = at["strength"]
                    if strength is None:
                        rows[feature] = {"strength": None, **at}
                        ok = False
                        reasons.append(f"{feature}: {at['reason']}")
                        continue
                fa = cell(record, g, kind, family, strength, "false_alarm")
                pw = cell(record, g, kind, family, strength, "power")
                good, why = judge(fa, pw)
                rows[feature] = {"family": family or "tidy", "strength": strength, "row": _row(fa, pw)}
            ok = ok and good
            reasons.append(f"{feature}: {why}")
        out["generators"][g] = {"eligible": ok, "conservative": ok and any("conservative" in r for r in reasons),
                                "reasons": reasons, "record_rows": rows}
    names = [g for g, v in out["generators"].items() if v["eligible"]]
    out["eligible"] = names
    if not names:
        out["no_eligible_reason"] = _conflict_text(out, present)
    return out


def _conflict_text(out: dict, present: dict) -> str:
    """S19 / edge case 9: no null in the record controls false alarms on this data, naming the features."""
    if out["undecided"]:
        return (f"no null in the record controls false alarms on this data: features undecided "
                f"({', '.join(sorted(out['undecided']))})")
    blocking = sorted({r.split(":")[0] for v in out["generators"].values() for r in v["reasons"]
                       if "above 5%" in r or "inconclusive" in r or "no record" in r or "beyond" in r})
    return ("no null in the record controls false alarms on this data"
            + (f"; features that rule every generator out: {', '.join(blocking)}" if blocking else "")
            + (f"; present: {', '.join(sorted(present))}" if present else ""))
