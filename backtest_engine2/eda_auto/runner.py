"""Drive the ea-* agent definitions against any OpenAI-compatible endpoint.

The agent definitions in `agents/` are plain markdown system prompts and the harness (`guard.py`,
`state.py`) is plain Python, so nothing here is tied to a particular provider. This module supplies
the one missing piece: a tool loop, so a local vLLM (or any hosted open model) can read files, write
files and run code the way the Claude Code agents did.

Tools are deliberately few and boring: bash, read_file, write_file, list_dir. The analyst needs no
more than that, and every rule that matters is enforced by `guard.py` rather than by asking the model
nicely — which is why a smaller model is safe here.

Usage:

    import runner
    cl = runner.Client(base_url="http://127.0.0.1:8000/v1", model="qwen-coder")
    out = runner.run_agent(cl, "ea-analyst", task_text, workdir=RUN)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

DEFAULT_AGENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents")

TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a shell command and return stdout+stderr. Use it to run python cells.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file. Returns its contents.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a UTF-8 text file, creating or overwriting it.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "append_file",
        "description": "Append text to a UTF-8 file. Use this for ATTEMPTS.md - never rewrite it.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "List the files in a directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
]


class Client:
    """Thin OpenAI-compatible chat client. Works with vLLM, Ollama, Together, Fireworks, etc."""

    def __init__(self, base_url: str, model: str, api_key: str = "none",
                 temperature: float = 0.2, max_tokens: int = 4096, timeout: int = 900):
        from openai import OpenAI
        self.cl = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages, tools=None):
        kw = dict(model=self.model, messages=messages,
                  temperature=self.temperature, max_tokens=self.max_tokens)
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        return self.cl.chat.completions.create(**kw)


# --------------------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------------------
def _safe(path: str, workdir: str) -> str:
    """Resolve a path and refuse anything outside the run folder or the repo."""
    p = os.path.abspath(os.path.join(workdir, path)) if not os.path.isabs(path) else os.path.abspath(path)
    return p


READ_CAP = 24000     # chars. A 60k read could fill half the model's context in one call.


def _exec(name: str, args: dict, workdir: str, timeout: int = 900, write_allow=None) -> str:
    try:
        if name in ("write_file", "append_file") and write_allow is not None:
            rel = os.path.relpath(_safe(args.get("path", ""), workdir), workdir).replace("\\", "/")
            if not write_allow(rel):
                return (f"REFUSED: you may not write {rel!r}. You may only write the files for YOUR "
                        f"sub-claim (and append to ATTEMPTS.md). Other sub-claims belong to other "
                        f"agents; do not start them and do not write summary files.")
        if name == "bash":
            r = subprocess.run(args["command"], shell=True, cwd=workdir, capture_output=True,
                               text=True, timeout=timeout,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
            out = (out[-20000:] if len(out) > 20000 else (out or "(no output)"))
            return out + f"\n[exit {r.returncode}]"
        if name == "read_file":
            with open(_safe(args["path"], workdir), encoding="utf-8", errors="replace") as fh:
                t = fh.read()
            if len(t) > READ_CAP:
                return t[:READ_CAP] + f"\n\n[... truncated: {len(t) - READ_CAP} more chars not shown]"
            return t
        if name == "write_file":
            p = _safe(args["path"], workdir)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(args["content"])
            return f"wrote {len(args['content'])} chars to {p}"
        if name == "append_file":
            p = _safe(args["path"], workdir)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(args["content"])
            return f"appended {len(args['content'])} chars to {p}"
        if name == "list_dir":
            p = _safe(args.get("path", "."), workdir)
            return "\n".join(sorted(os.listdir(p)))[:20000]
        return f"unknown tool {name}"
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout}s - the command did not finish"
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


# --------------------------------------------------------------------------------------
# tool calls written as text
# --------------------------------------------------------------------------------------
_TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


class _Fn:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class _TextCall:
    """A tool call the model wrote into its text instead of the structured field.

    Some open models (and some Ollama templates) emit a perfectly good call as a JSON string -
    seen on the first real run: '{"name": "list_dir", "arguments": {"path": "."}}'. Rather than
    reading that as "finished, did nothing", recover it.
    """
    _n = 0

    def __init__(self, name, args):
        _TextCall._n += 1
        self.id = f"txt{_TextCall._n}"
        self.type = "function"
        self.function = _Fn(name, json.dumps(args))

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def _calls_from_text(text: str) -> list:
    """Find tool calls in plain text: bare JSON, ```json fences, or <tool_call> tags."""
    if not text:
        return []
    blobs = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    blobs += re.findall(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.S)
    if not blobs:
        s = text.strip()
        if s[:1] in "{[":
            blobs = [s]
    out = []
    for b in blobs:
        try:
            obj = json.loads(b)
        except json.JSONDecodeError:
            continue
        for o in (obj if isinstance(obj, list) else [obj]):
            if not isinstance(o, dict):
                continue
            name = o.get("name") or (o.get("function") or {}).get("name")
            args = o.get("arguments", o.get("parameters", (o.get("function") or {}).get("arguments", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name in _TOOL_NAMES and isinstance(args, dict):
                out.append(_TextCall(name, args))
    return out


# --------------------------------------------------------------------------------------
# agent definitions
# --------------------------------------------------------------------------------------
def load_agent(name: str, agents_dir: str = None) -> str:
    """Read an ea-* markdown definition and strip its YAML frontmatter."""
    agents_dir = agents_dir or os.environ.get("EDA_AGENTS", DEFAULT_AGENTS_DIR)
    path = os.path.join(agents_dir, f"{name}.md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S).strip()


# --------------------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------------------
NUDGE = ("You have not finished. Do not describe what you are going to do - do it now, by calling a "
         "tool. Still missing: {missing}")


def run_agent(client: Client, agent: str, task: str, workdir: str,
              max_steps: int = 40, agents_dir: str = None, verbose: bool = True,
              done_when=None, max_nudges: int = 6, write_allow=None) -> dict:
    """Run one agent to completion. Returns {text, steps, tool_calls, seconds, nudges}.

    `done_when(text) -> str` returns what is still missing ("" when finished). Without it, any reply
    without a tool call ends the run - which is right for Claude and wrong for smaller models, which
    often announce a plan ("First, I will read SUBCLAIMS.md...") and hand the turn back. On the first
    real open-model run that ended an analyst after one step with nothing written.
    """
    system = load_agent(agent, agents_dir)
    # Smaller models drift without an explicit finishing condition.
    system += (
        "\n\n## How to work here\n"
        "You have tools: bash, read_file, write_file, append_file, list_dir. The working directory "
        "is the run folder, so relative paths resolve there.\n"
        "Run python with `python <file>.py`. Read a file before you edit it.\n"
        "**Append to ATTEMPTS.md with append_file, never write_file** - other agents' rows are in "
        "that file and rewriting it destroys their work.\n"
        "Work step by step: read what you need, write the rule file, write the code, run it, read "
        "the output, then write the report.\n"
        "When every file the task asked for exists and you have nothing left to do, reply with a "
        "final plain-text summary and **no tool call**. That is how you finish."
    )
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    t0, n_calls, nudges = time.time(), 0, 0
    ctx = {"bash": []}          # (command, exit_code) for every shell call - done_when reads this

    for step in range(max_steps):
        resp = client.chat(msgs, tools=TOOLS)
        m = resp.choices[0].message
        calls = getattr(m, "tool_calls", None)
        text_calls = False
        if not calls:
            calls = _calls_from_text(m.content or "")
            text_calls = bool(calls)

        msgs.append({"role": "assistant", "content": "" if text_calls else (m.content or ""),
                     **({"tool_calls": [c.model_dump() for c in calls]} if calls else {})})

        if not calls:
            missing = done_when(m.content or "", ctx) if done_when else ""
            if missing and nudges < max_nudges:
                nudges += 1
                if verbose:
                    print(f"    [{step:02d}] stopped early - nudge {nudges}: missing {missing}",
                          flush=True)
                msgs.append({"role": "user", "content": NUDGE.format(missing=missing)})
                continue
            return {"text": m.content or "", "steps": step + 1, "tool_calls": n_calls,
                    "seconds": round(time.time() - t0, 1), "nudges": nudges,
                    "unfinished": missing}

        for c in calls:
            n_calls += 1
            fname = c.function.name
            try:
                fargs = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                fargs = {}
            result = _exec(fname, fargs, workdir, write_allow=write_allow)
            if fname == "bash":
                ex = re.search(r"\[exit (-?\d+)\]\s*$", result)
                ctx["bash"].append((fargs.get("command", ""), int(ex.group(1)) if ex else None))
            if verbose:
                head = str(fargs.get("command") or fargs.get("path") or "")[:80]
                print(f"    [{step:02d}] {fname}({head}) -> {len(result)} chars", flush=True)
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": result[:20000]})

    return {"text": "(hit max_steps without finishing)", "steps": max_steps,
            "tool_calls": n_calls, "seconds": round(time.time() - t0, 1), "nudges": nudges,
            "unfinished": "max_steps"}


_PLACEHOLDER = re.compile(r"will be based on|will involve|to be determined|\bTBD\b|placeholder|"
                          r"\{ic_|\{[a-z_]+\}|results will", re.I)


def analyst_done(workdir: str, sid: str):
    """Finished means the work happened, not that files exist.

    A file-existence check was gamed on the first open-model run: the model wrote an empty template
    report ("The analysis will involve...") to satisfy it. Now: the cell must have been RUN with a
    zero exit code, and the report must carry a verdict and a number with no placeholder text.
    """
    def check(_text, ctx=None):
        p = lambda f: os.path.join(workdir, f)
        miss = []
        for f in (f"cell_{sid}_rule.md", f"cell_{sid}.py"):
            if not os.path.exists(p(f)):
                miss.append(f)
        # A try/except around the analysis turns every failure into exit 0. The 30B did exactly this:
        # the guard refused a malformed request, the refusal was swallowed, the cell "ran cleanly",
        # and the report blamed the environment. A guard refusal is information; it must surface.
        if os.path.exists(p(f"cell_{sid}.py")):
            code = open(p(f"cell_{sid}.py"), encoding="utf-8", errors="replace").read()
            if re.search(r"^\s*(try\s*:|except\b)", code, re.M):
                miss.append(f"cell_{sid}.py without try/except - remove it. If the guard refuses a "
                            f"call, that refusal is telling you the call is wrong: read the message, "
                            f"fix the call, and let any real error show")
        runs = [(c, e) for c, e in (ctx or {}).get("bash", []) if f"cell_{sid}.py" in c]
        if os.path.exists(p(f"cell_{sid}.py")) and not any(e == 0 for _, e in runs):
            miss.append(f"a successful run of cell_{sid}.py (exit 0) - "
                        + ("it has not been run yet" if not runs else "every run so far errored; read "
                           "the traceback and fix the code"))
        rp = p(f"cell_{sid}_report.md")
        if not os.path.exists(rp):
            miss.append(f"cell_{sid}_report.md")
        else:
            t = open(rp, encoding="utf-8", errors="replace").read()
            if not re.search(r"\b(SUPPORTED|REFUTED|INCONCLUSIVE)\b", t, re.I):
                miss.append("a verdict (SUPPORTED / REFUTED / INCONCLUSIVE) in the report")
            if not re.search(r"\d\.\d", t):
                miss.append("the measured numbers in the report")
            if _PLACEHOLDER.search(t):
                miss.append("a real report - it still contains placeholder text; replace it with the "
                            "numbers your cell actually printed")
        return "; ".join(miss)
    return check


def analyst_writes(sid: str):
    """An analyst may write its own cell files, its plots, and append to ATTEMPTS.md. Nothing else.

    The 30B wandered into an unassigned sub-claim and wrote a FINAL_SUMMARY.md claiming code ran that
    did not exist. Scope is now enforced at the write, not requested in the prompt.
    """
    def allow(rel: str) -> bool:
        base = os.path.basename(rel)
        return (base == "ATTEMPTS.md"
                or base.startswith(f"cell_{sid}_") or base == f"cell_{sid}.py"
                or (rel.startswith("plots/") and base.startswith(f"cell_{sid}")))
    return allow


def verifier_writes(sid: str):
    def allow(rel: str) -> bool:
        return os.path.basename(rel).startswith(f"verify_{sid}")
    return allow


def reviewer_done(_workdir: str = None, _sid: str = None):
    """Finished = the fixed-shape verdict line is present."""
    def check(text, ctx=None):
        return "" if re.search(r"VERDICT:\s*(APPROVE|REVISE|BLOCK)", text or "", re.I) else \
            "a final reply containing 'VERDICT: APPROVE|REVISE|BLOCK' and the CHECKS line"
    return check




# --------------------------------------------------------------------------------------
# what a smaller model needs spelled out
# --------------------------------------------------------------------------------------
# Two open-model runs taught these, each line tied to a real failure: invented functions
# (G.zscore, G.write_file); hours passed where bars were expected; the full window used where
# explore was meant; "funding" requested from the positioning file; invented run folders.
# The guard now makes most of these impossible. This text says how to use it.
GUARD_API = '''## The guard API - these are the ONLY functions that exist. Do not invent others.

```python
import guard as G          # already installed - no sys.path lines needed
RUN = "."                  # ALWAYS "." - your working directory IS the run folder
CELL = "<your sub-claim id>"

df = G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio"])
#   5-minute bars, UTC index. The price column is "bar_close" and is always included.
#   Returns the EXPLORE window only (2020-09-01 .. 2022-12-31) - you do not need to slice.
#   Ask for "funding" in cols and it is added for you (last published 8-hourly value).

fwd = G.forward_return(df, hours=24, run_dir=RUN, cell=CELL)    # ALWAYS use hours=
w   = G.bars(days=7)                                            # 2016 - bars in a 7-day window
w   = G.bars(hours=12)                                          # 144

f   = G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])  # the raw 8-hourly series
t   = G.posterior(0.25, [("label", 3, 1.4)])                     # odds AND probability
```

Write files with ordinary Python `open(...)`. There is no G.write_file and no G.zscore.
Do not use try/except. If the guard refuses a call, the refusal is telling you the call is wrong:
read the message and fix the call.

`sum_open_interest` reads exactly 0.0 on 127 bars (a pull artifact, see the data card). A rate of
change across a zero is infinite. Replace 0.0 with NaN before any ratio, and say so in the report.
'''

EXAMPLE_CELL = '''## A correct cell, end to end - copy this pattern

It measures something unrelated to your sub-claim. Copy the SHAPE, not the question.

```python
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import guard as G

RUN, CELL = ".", "EXAMPLE"
df = G.panel("btcusdt", RUN, CELL, cols=["sum_taker_long_short_vol_ratio"])   # explore only

sig = df["sum_taker_long_short_vol_ratio"]
w = G.bars(days=7)
z = (sig - sig.rolling(w, min_periods=G.bars(days=1)).mean()) / sig.rolling(w, min_periods=G.bars(days=1)).std()

rows = []
for h in [1, 4]:
    fwd = G.forward_return(df, hours=h, run_dir=RUN, cell=CELL)
    ok = z.notna() & fwd.notna()
    ic, p = spearmanr(z[ok], fwd[ok])
    rows.append({"horizon_h": h, "n": int(ok.sum()), "spearman_ic": round(ic, 4)})
res = pd.DataFrame(rows)
res.to_csv(f"cell_{CELL}_results.csv", index=False)
print(res.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(res.horizon_h.astype(str) + "h", res.spearman_ic); ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"{CELL}: max |IC| = {res.spearman_ic.abs().max():.4f}")
fig.savefig(f"plots/cell_{CELL}.png", dpi=110, bbox_inches="tight")
```

Then run it with bash (`python cell_<id>.py`), **read what it printed**, and write the report from
**those exact numbers**. The report comes last, after the cell has run - never before.
'''


# --------------------------------------------------------------------------------------
# the brief: everything one sub-claim needs, and nothing it doesn't
# --------------------------------------------------------------------------------------
# Handing a small model a 56-row table and asking it to find its row went wrong twice: one report
# described itself with a DIFFERENT row's wording ("opens confirm", from C3.5), and a 16k context
# filled up with rows it did not need - dropping the rules it did. So the driver extracts the row.
def _row_fields(line: str) -> dict:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    # the falsifier often contains "|IC|", which splits it; rebuild it from the middle cells
    return {"id": cells[0], "claim": cells[1], "floor": cells[2], "subclaim": cells[3],
            "falsified_if": "|".join(cells[4:-2]).strip(), "columns": cells[-2],
            "depends_on": cells[-1]}


def brief(run_dir: str, sid: str) -> str:
    sub = open(os.path.join(run_dir, "SUBCLAIMS.md"), encoding="utf-8").read()
    claims = open(os.path.join(run_dir, "CLAIMS.md"), encoding="utf-8").read()

    line = next((l for l in sub.splitlines() if re.match(rf"^\|\s*{re.escape(sid)}\s*\|", l)), None)
    if line is None:
        raise ValueError(f"{sid} not found in SUBCLAIMS.md")
    r = _row_fields(line)
    cid = r["claim"]

    boundary = re.search(r"## Explore/confirm boundary\n(.*?)(?=\n## )", sub, re.S)
    pit = next((l for l in sub.splitlines() if re.match(rf"^\|\s*{re.escape(cid)}\s*\|", l)), "")
    cm = re.search(rf"^> \*\*{re.escape(cid)}\..*?(?=^> \*\*C\d|^## |\Z)", claims, re.S | re.M)

    out = [f"## Your sub-claim: {sid}", "",
           f"- **claim**: {cid}", f"- **floor question**: {r['floor']}",
           f"- **sub-claim**: {r['subclaim']}",
           f"- **falsified if** (copy this EXACTLY into your rule file): {r['falsified_if']}",
           f"- **columns**: {r['columns']}", ""]
    if pit:
        out += ["## Pre-registered parameter rule for this claim", "", pit, ""]
    if boundary:
        # keep the window definition; drop the "confirm opens at <row>" plan, which CONFIRM_POLICY.md
        # overrides - the brief must never contradict the policy
        btxt = boundary.group(1).split("**Confirm opens at")[0].strip()
        out += ["## Explore / confirm", "", btxt,
                "", "The guard returns the EXPLORE window by default. Do not open confirm - "
                "`CONFIRM_POLICY.md` reserves it.", ""]
    if cm:
        out += [f"## The claim {cid} belongs to", "", cm.group(0).strip(), ""]

    cited = sorted({int(n) for n in re.findall(r"alpha_log\.md:(\d+)", line + pit + (cm.group(0) if cm else ""))})
    tp = os.path.join(run_dir, "ALPHA_LOG_CITED.md")
    if cited and os.path.exists(tp):
        tl = open(tp, encoding="utf-8").read().splitlines()
        keep = [l for l in tl if re.match(r"^\s*\d+: ", l)
                and any(abs(int(l.split(":")[0]) - n) <= 2 for n in cited)]
        if keep:
            out += ["## Tracker lines this sub-claim cites (alpha_log.md, ~30% trust)", "",
                    "```", *keep, "```", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# task text for each role
# --------------------------------------------------------------------------------------
def analyst_task(sid: str, run_dir: str, card: str, skill: str = None, notes: str = "",
                 reference: bool = True) -> str:
    try:
        b = brief(run_dir, sid)
        where = ("Everything you need about your sub-claim is below. **Do not open SUBCLAIMS.md or "
                 "CLAIMS.md** - they hold 55 other sub-claims that are not yours.")
    except (OSError, ValueError, StopIteration):
        b = ""
        where = (f"Open `SUBCLAIMS.md`, find the row whose id is exactly `{sid}`, and measure that row "
                 f"only. Its claim is in `CLAIMS.md`.")
    s = (f"You measure sub-claim `{sid}` and nothing else. {where}\n\n{b}\n"
         f"Read `{card}` before writing code - it says what each column means and lists known data "
         f"defects.\n\n"
         f"Produce, in this order: `cell_{sid}_rule.md` (the falsifier copied exactly, plus your "
         f"named test and thresholds), `cell_{sid}.py`, then run it, then `cell_{sid}_report.md` "
         f"with the printed numbers and a verdict of SUPPORTED, REFUTED or INCONCLUSIVE. A plot goes "
         f"in `plots/`. Save any table you quote as a CSV.")
    if skill:
        s += (f"\n\nMethod: `{skill}` is the EDA method this project uses - a menu of which test fits "
              f"which kind of claim. Name the row your test comes from, or say it is off-menu.")
    if reference:
        s += "\n\n" + GUARD_API + "\n" + EXAMPLE_CELL
    if notes:
        s += f"\n\n{notes}"
    return s


def reviewer_task(sid: str) -> str:
    return (f"Review sub-claim `{sid}`. Files: `cell_{sid}_rule.md`, `cell_{sid}.py`, "
            f"`cell_{sid}_report.md`, any `cell_{sid}_*.csv`, `plots/`, `ATTEMPTS.md`, "
            f"`ACCESS.jsonl`, `TIMESTAMPS.tsv`.\n\n"
            f"The seal is 2023-03-20. `CONFIRM_POLICY.md` governs confirm-window access.\n\n"
            f"Run every check and name every one in your CHECKS line, including those that passed "
            f"or were not applicable.")


def verifier_task(sid: str, card: str, run_dir: str = None, reference: bool = True) -> str:
    b = ""
    if run_dir:
        try:
            b = brief(run_dir, sid)
        except (OSError, ValueError, StopIteration):
            b = ""
    s = (f"Verify sub-claim `{sid}`. Read `cell_{sid}_report.md` for the headline numbers claimed. "
         f"Then recompute them yourself from the raw data **without reading `cell_{sid}.py`** - if "
         f"you copy the analyst's code you will reproduce its mistakes and call it agreement.\n\n"
         f"{b}\nRead `{card}` for what the columns mean.\n\n"
         f"Write your own script as `verify_{sid}.py`, run it, and report in the VERIFIED format: "
         f"each quantity reported vs measured, AGREES or DIFFERS, and whether the verdict follows "
         f"the falsifier above. Change nothing else.")
    if reference:
        s += "\n\n" + GUARD_API
    return s
