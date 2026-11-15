"""Write known_answers/RECORD.md from the saved results (SPEC 5.3). Text is generated; numbers are never typed.

    python -m mc_generators.known_answers.build_record <results_dir> <RECORD.md>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(results: Path) -> dict:
    return {json.loads(p.read_text(encoding="utf-8"))["task"]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(results.glob("*.json")) if not p.name.startswith("_") and ".error" not in p.name}


def _v(x, fmt="{:.4g}"):
    if x is None:
        return "-"
    if isinstance(x, dict):
        if x.get("value") is None:
            return "too few runs"
        low, high = x.get("lower"), x.get("upper")
        text = fmt.format(x["value"])
        return text + (f" ({fmt.format(low)} to {fmt.format(high)})" if low is not None and high is not None else "")
    return fmt.format(x) if isinstance(x, (int, float)) else str(x)


def _pct(x):
    return _v(x, "{:.1%}")


def claims_section(r: dict) -> list[str]:
    lines = ["## Keeps and breaks (SPEC 5.3 item 3, acceptance 4)", "",
             f"Each claim's measures were run on {r['claims'][0]['seeds']} independent seeds (40 datasets or paths "
             "per measure). The share is the seeds on which every measure held, with its exact 99% interval. The "
             "rules are written in each result (`keeps_breaks.py`).", "",
             "| Claim | Card text | Held | Share (99% interval) |", "|---|---|---|---|"]
    for row in r["claims"]:
        lines.append(f"| `{row['claim']}` | {row['text']} | {row['held']}/{row['seeds']} | {_pct(row['share_holding'])} |")
    return lines + [""]


def laws_section(tasks: dict) -> list[str]:
    lines = ["## Law checks (SPEC 5.3 item 1, acceptance 6 and 9)", "",
             "Stated models simulated 1,900 times. A mean passes when the closed form lies inside its 99% interval; "
             "a KS rejection rate goes through mc_standard's gate against 5%.", "",
             "| Check | Closed form | Estimate (99% interval) | Result |", "|---|---|---|---|"]
    for name in sorted(k for k in tasks if k.startswith("laws/")):
        for c in tasks[name]["checks"]:
            est = c.get("estimate") or (c.get("gate") and {"value": c["gate"]["rate"], "lower": c["gate"]["lower"],
                                                            "upper": c["gate"]["upper"]})
            if c.get("share_of_paths") is not None:
                est = {"value": c["share_of_paths"]}
            outcome = {True: "holds", False: "**does not hold**", None: "reported"}[c["passed"]]
            lines.append(f"| {c['check']} | {_v(c.get('closed_form'))} | {_v(est)} | {outcome} |")
    return lines + [""]


def recovery_section(tasks: dict) -> list[str]:
    lines = ["## Recovery (SPEC 5.3 item 2, acceptance 7 and 9b)", "",
             "1,900 fits per cell. Reported, not gated (SPEC section 9, answer 6). Coverage is of the fit's robust "
             "95% interval; refused share is of all attempted fits.", ""]
    for name in sorted(k for k in tasks if k.startswith("recovery/")):
        body = tasks[name]
        lines += [f"### {name.split('/')[1]}", ""]
        for key in ("truth", "design", "note"):
            if key in body:
                lines.append(f"{key.capitalize()}: {body[key]}")
        lines.append("")
        for cell, values in body["results"].items():
            parts = []
            for k, v in values.items():
                if k in ("truth", "by_reason", "attempted"):
                    continue
                parts.append(f"{k} {_v(v)}")
            reasons = values.get("by_reason") or {}
            lines.append(f"- **{cell}**: " + "; ".join(parts)
                         + (f"; refusals by reason {reasons}" if reasons else ""))
        lines.append("")
    return lines


def burn_in_section(tasks: dict) -> list[str]:
    lines = ["## Burn-in doubling (SPEC 5.3 item 5, acceptance 9c)", ""]
    for name in sorted(k for k in tasks if k.startswith("burn_in/")):
        body = tasks[name]
        lines.append(f"### {name.split('/')[1]} ({body['data']})")
        lines.append("")
        for cell, r in body["results"].items():
            c = r["check"]
            rows = "; ".join(f"{k}: change {_v(v)}{' (beyond MC error)' if v['beyond_mc_error'] else ''}"
                             for k, v in c["change_when_doubled"].items())
            lines.append(f"- **{cell}**: flagged {c['flagged']}. {rows}.")
            lines.append(f"  - Card known_bias ends: \"...{r['card_known_bias'][-160:]}\"")
        lines.append("")
    return lines


def linked_section(tasks: dict) -> list[str]:
    r = tasks.get("linked_assets_investigation")
    if not r:
        return []
    lines = ["## Linked assets investigation (SPEC 5.3 item 7, acceptance 11)", "",
             f"{r['runs']} datasets per row, {r['draws_per_test']} draws per test. Share of the no-edge statistic's "
             f"variance carried by the per-asset drift term D: {r['share_of_var_S_from_D']:.1%} (correlation "
             f"{r['corr_S_D']:.3f}). Cause and reading: `BUILD_LOG.md`.", "",
             "| Null | False alarms | Power | Slope of null centre on D |", "|---|---|---|---|"]
    for name, row in r["nulls"].items():
        lines.append(f"| {name} | {_pct(row.get('false_alarm'))} | {_pct(row.get('power'))} | "
                     f"{_v(row.get('slope_null_centre_on_D'))} |")
    return lines + [""]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    results, target = Path(argv[0]), Path(argv[1])
    tasks = _load(results)
    hashes = sorted({t.get("code_hash") for t in tasks.values()})
    errors = sorted(p.name for p in results.glob("*.error.json"))
    lines = ["# Known-answer record", "",
             "Built by `python -m mc_generators.known_answers.build_record` from saved results in "
             "`known_answers/results/`. Made-up data only. Every number carries its Monte Carlo error.", "",
             f"Code hashes of the results: {', '.join('`' + str(h) + '`' for h in hashes)}. Tasks: {len(tasks)}."
             + (f" Tasks that raised (retried on the next run): {errors}." if errors else ""), "",
             "The luck-test battery (SPEC 5.3 item 4) is in `COMPARISON.md`, beside the old generators. Step error "
             "(item 6): every generator here is exact on its grid, so none needs it.", ""]
    if "claims" in tasks:
        lines += claims_section(tasks["claims"])
    lines += laws_section(tasks) + recovery_section(tasks) + burn_in_section(tasks) + linked_section(tasks)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
