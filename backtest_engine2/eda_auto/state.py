"""Run state: what is done, what is running, what can start now.

The loop needs one question answered cheaply and correctly: **which sub-claims can be dispatched
right now?** That is any sub-claim whose dependencies are all finished. Everything else here exists
to answer that after a crash, a session limit, or a day away.

State lives in RUN_STATE.json next to the cells, so a run survives losing the session that started
it. Nothing here calls a model or touches market data.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone

PENDING, RUNNING, REVIEW, DONE, BLOCKED = "pending", "running", "review", "done", "blocked"
OPEN_STATES = (PENDING, RUNNING, REVIEW)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def path(run_dir: str) -> str:
    return os.path.join(run_dir, "RUN_STATE.json")


def load(run_dir: str) -> dict:
    p = path(run_dir)
    if not os.path.exists(p):
        return {"run_dir": run_dir, "created": _now(), "stage": "planning", "subclaims": {},
                "log": []}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(st: dict) -> None:
    st["updated"] = _now()
    with open(path(st["run_dir"]), "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2)


def note(st: dict, msg: str) -> None:
    st.setdefault("log", []).append({"t": _now(), "msg": msg})


# ---------------------------------------------------------------------------------------
# ingest the planner's decomposition
# ---------------------------------------------------------------------------------------
def ingest_subclaims(run_dir: str, md_path: str | None = None) -> dict:
    """Parse SUBCLAIMS.md into state. Expects a markdown table with id / depends on columns."""
    st = load(run_dir)
    md_path = md_path or os.path.join(run_dir, "SUBCLAIMS.md")
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.readlines()

    header, rows = None, []
    for ln in lines:
        if not ln.strip().startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if set("".join(cells)) <= set("-: "):          # separator row
            continue
        low = [c.lower() for c in cells]
        # A header row - the first one, or a repeated one from a second table further down the file.
        if low and low[0] == "id":
            header = low
            continue
        if header is None and "id" in low:
            header = low
            continue
        if header:
            # A cell may contain an unescaped '|' (falsified-if text loves "A | OR B"), which splits
            # the row into more cells than there are columns. The id is still first and the
            # dependency is still last, and those two are all the scheduler needs to be right.
            r = dict(zip(header, cells))
            if len(cells) > len(header):
                r[header[-1]] = cells[-1]
                r["_ragged"] = True
            rows.append(r)

    if header is None:
        raise ValueError(f"{md_path}: found no table with an 'id' column")

    dep_key = next((k for k in header if "depend" in k), None)
    claim_key = next((k for k in header if k == "claim"), None)

    for r in rows:
        sid = r.get("id", "").strip()
        if not sid or sid.startswith("-"):
            continue
        raw = (r.get(dep_key, "") if dep_key else "").strip()
        # A parenthetical is a note, not a dependency: "(C3.1 for context, not blocking)" is
        # independent. Dashes of every flavour mean the same as empty.
        raw = re.sub(r"\([^)]*\)", " ", raw).strip()
        if raw.lower() in ("", "-", "--", "–", "—", "none", "n/a", "na"):
            deps = []
        else:
            deps = []
            for d in re.split(r"[,;+]| and ", raw):
                d = d.strip().strip("`*")
                if re.fullmatch(r"[A-Za-z]?\d+(?:\.\d+)+", d):     # looks like a sub-claim id
                    deps.append(d)
        prev = st["subclaims"].get(sid, {})
        st["subclaims"][sid] = {
            "id": sid,
            "claim": r.get(claim_key, "") if claim_key else "",
            "text": r.get("sub-claim", "") or r.get("subclaim", ""),
            "depends_on": deps,
            "state": prev.get("state", PENDING),
            "attempts": prev.get("attempts", 0),
            "verdict": prev.get("verdict"),
            "issues": prev.get("issues", []),
        }
    st["stage"] = "testing"
    note(st, f"ingested {len(st['subclaims'])} sub-claims from {os.path.basename(md_path)}")
    save(st)
    return st


# ---------------------------------------------------------------------------------------
# the question the loop asks
# ---------------------------------------------------------------------------------------
def ready(run_dir: str, limit: int | None = None) -> list:
    """Sub-claims that can be dispatched right now: pending, with every dependency done."""
    st = load(run_dir)
    done = {k for k, v in st["subclaims"].items() if v["state"] == DONE}
    out = [v for v in st["subclaims"].values()
           if v["state"] == PENDING and all(d in done for d in v["depends_on"])]
    out.sort(key=lambda v: (len(v["depends_on"]), v["id"]))
    return out[:limit] if limit else out


def stuck(run_dir: str) -> list:
    """Pending sub-claims waiting on something that can never finish - a typo'd or blocked dep."""
    st = load(run_dir)
    ids = set(st["subclaims"])
    dead = {k for k, v in st["subclaims"].items() if v["state"] == BLOCKED}
    bad = []
    for v in st["subclaims"].values():
        if v["state"] != PENDING:
            continue
        missing = [d for d in v["depends_on"] if d not in ids]
        blocked = [d for d in v["depends_on"] if d in dead]
        if missing or blocked:
            bad.append({"id": v["id"], "missing_deps": missing, "blocked_deps": blocked})
    return bad


def mark(run_dir: str, sid: str, state: str, verdict: str | None = None,
         issues: list | None = None) -> dict:
    st = load(run_dir)
    if sid not in st["subclaims"]:
        raise KeyError(f"{sid} is not in this run. Known: {sorted(st['subclaims'])[:10]}")
    sc = st["subclaims"][sid]
    sc["state"] = state
    if state == RUNNING:
        sc["attempts"] += 1
    if verdict is not None:
        sc["verdict"] = verdict
    if issues is not None:
        sc["issues"] = issues
    note(st, f"{sid} -> {state}" + (f" ({verdict})" if verdict else ""))
    save(st)
    return st


# ---------------------------------------------------------------------------------------
# reading a reviewer verdict without a human in the middle
# ---------------------------------------------------------------------------------------
def parse_review(text: str) -> dict:
    """Pull VERDICT / CHECKS / ISSUE+REQUIRED FIX out of a reviewer's fixed-shape output."""
    verdict = None
    m = re.search(r"^\s*VERDICT:\s*(APPROVE|REVISE|BLOCK)", text, re.M | re.I)
    if m:
        verdict = m.group(1).upper()

    checks = {}
    mc = re.search(r"^\s*CHECKS:\s*(.+)$", text, re.M | re.I)
    if mc:
        for part in mc.group(1).split("|"):
            bits = part.strip().split()
            if len(bits) >= 2:
                checks[bits[0]] = bits[1].lower()

    issues = []
    for im in re.finditer(
            r"^\s*ISSUE\s+(\d+)\s*\|\s*(HIGH|MODERATE)\s*\|\s*([^|]*)\|\s*(.+?)\s*$"
            r"(?:\n\s*REQUIRED FIX:\s*(.+?)\s*$)?",
            text, re.M | re.I):
        issues.append({"n": int(im.group(1)), "priority": im.group(2).upper(),
                       "where": im.group(3).strip(), "what": im.group(4).strip(),
                       "fix": (im.group(5) or "").strip()})

    unreported = [k for k, v in checks.items() if v not in ("pass", "fail", "n/a")]
    return {"verdict": verdict, "checks": checks, "issues": issues,
            "n_checks_reported": len(checks), "unreported": unreported,
            "parsed": verdict is not None}


def next_state_for(verdict: str) -> str:
    return {"APPROVE": DONE, "REVISE": PENDING, "BLOCK": BLOCKED}[verdict]


# ---------------------------------------------------------------------------------------
def stamp_times(run_dir: str) -> str:
    """Write TIMESTAMPS.tsv: the filesystem's own answer to 'was the rule written before the code?'

    Reviewers have read-only tools and cannot stat a file, so check 1 - pre-commitment, the most
    important check they run - kept degrading into "the file says it was written first", which is
    circular. This puts the real mtimes somewhere they can read, generated by code from
    os.path.getmtime rather than by anyone's judgement.
    """
    rows = []
    for fn in sorted(os.listdir(run_dir)):
        m = re.match(r"^cell_(.+?)(_rule\.md|\.py|_report\.md)$", fn)
        if m:
            rows.append((m.group(1), m.group(2), fn, os.path.getmtime(os.path.join(run_dir, fn))))

    by_id: dict = {}
    for sid, kind, fn, mt in rows:
        by_id.setdefault(sid, {})[kind] = (fn, mt)

    out = ["# TIMESTAMPS — generated from the filesystem, not from any file's own claim about itself",
           "#",
           "# PRE_COMMIT_OK means cell_<id>_rule.md is strictly older than cell_<id>.py.",
           "# If it says NO, the rule was written after its own code: that is a blocking failure.",
           "#",
           "id\trule_mtime\tcode_mtime\treport_mtime\tPRE_COMMIT_OK"]
    for sid in sorted(by_id):
        d = by_id[sid]
        r = d.get("_rule.md"); c = d.get(".py"); p = d.get("_report.md")
        fmt = lambda x: datetime.fromtimestamp(x[1], timezone.utc).isoformat(timespec="seconds") if x else "-"
        if r and c:
            ok = "YES" if r[1] < c[1] else "NO"
        else:
            ok = "MISSING_RULE" if not r else "NO_CODE_YET"
        out.append(f"{sid}\t{fmt(r)}\t{fmt(c)}\t{fmt(p)}\t{ok}")

    path_ = os.path.join(run_dir, "TIMESTAMPS.tsv")
    with open(path_, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    return "\n".join(out)


def summary(run_dir: str) -> str:
    st = load(run_dir)
    if not st["subclaims"]:
        return f"{run_dir}: stage={st.get('stage')}, no sub-claims ingested yet"
    counts = {}
    for v in st["subclaims"].values():
        counts[v["state"]] = counts.get(v["state"], 0) + 1
    r = ready(run_dir)
    lines = [f"{os.path.basename(run_dir)}  stage={st.get('stage')}",
             "  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())),
             f"  ready to dispatch now: {[v['id'] for v in r] or 'none'}"]
    bad = stuck(run_dir)
    if bad:
        lines.append(f"  STUCK: {bad}")
    blocked = [v["id"] for v in st["subclaims"].values() if v["state"] == BLOCKED]
    if blocked:
        lines.append(f"  BLOCKED, needs a human: {blocked}")
    if not any(v["state"] in OPEN_STATES for v in st["subclaims"].values()):
        lines.append("  ALL SUB-CLAIMS CLOSED - ready to synthesize")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    print(summary(sys.argv[1] if len(sys.argv) > 1 else "."))
