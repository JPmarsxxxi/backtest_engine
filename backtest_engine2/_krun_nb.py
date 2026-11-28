"""Execute a cell against the persistent kernel AND store its outputs in the notebook.

_krun.py prints to stdout and leaves the .ipynb with empty `outputs`, so the notebook is code with
no results in it. This captures every stream/result/image/error message, writes them into the
target notebook cell, and also tees the plain text to logs/cell_NN.log.

    python _krun_nb.py _x099_kernel.json <nb.ipynb> <cell_index_0based> <source.py> [timeout_s]

The notebook cell's source is replaced by <source.py> before running, so the notebook always shows
exactly the code that produced the outputs beneath it.
"""
import json
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from jupyter_client import BlockingKernelClient

conn, nb_path, cell_ix, src_path = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
timeout = int(sys.argv[5]) if len(sys.argv) > 5 else 1800

source = src_path.read_text(encoding="utf-8")

nb = json.loads(nb_path.read_text(encoding="utf-8")) if nb_path.exists() else {
    "cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                             "name": "python3"},
                              "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5}
while len(nb["cells"]) <= cell_ix:
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "id": uuid.uuid4().hex[:8], "metadata": {}, "outputs": [], "source": []})

kc = BlockingKernelClient()
kc.load_connection_file(conn)
kc.start_channels()
kc.wait_for_ready(timeout=60)

# matplotlib figures only emit display_data under the inline backend
kc.execute("%matplotlib inline", store_history=False)
while True:
    m = kc.get_iopub_msg(timeout=60)
    if m["msg_type"] == "status" and m["content"].get("execution_state") == "idle":
        break

started = datetime.now()
kc.execute(source)

outputs, plain = [], []
while True:
    try:
        msg = kc.get_iopub_msg(timeout=timeout)
    except Exception:
        plain.append(f"\n[runner] TIMEOUT after {timeout}s\n")
        break
    mt, c = msg["msg_type"], msg.get("content", {})

    if mt == "stream":
        txt = c.get("text", "")
        outputs.append({"output_type": "stream", "name": c.get("name", "stdout"),
                        "text": txt.splitlines(keepends=True)})
        plain.append(txt)
        print(txt, end="", flush=True)
    elif mt in ("execute_result", "display_data"):
        data = c.get("data", {})
        outputs.append({"output_type": mt, "data": data, "metadata": c.get("metadata", {}),
                        **({"execution_count": c.get("execution_count")} if mt == "execute_result" else {})})
        if "text/plain" in data and "image/png" not in data:
            t = data["text/plain"]
            t = t if isinstance(t, str) else "".join(t)
            plain.append(t + "\n")
            print(t, flush=True)
        if "image/png" in data:
            plain.append("[figure rendered inline]\n")
            print("[figure rendered inline]", flush=True)
    elif mt == "error":
        tb = [re.sub(r"\x1b\[[0-9;]*m", "", l) for l in c.get("traceback", [])]
        outputs.append({"output_type": "error", "ename": c.get("ename", ""),
                        "evalue": c.get("evalue", ""), "traceback": tb})
        blob = f"ERROR: {c.get('ename')}: {c.get('evalue')}\n" + "\n".join(tb)
        plain.append(blob)
        print(blob, file=sys.stderr, flush=True)
    elif mt == "status" and c.get("execution_state") == "idle":
        break

kc.stop_channels()

cell = nb["cells"][cell_ix]
cell["source"] = source.splitlines(keepends=True)
cell["outputs"] = outputs
cell["execution_count"] = cell_ix + 1
nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

logdir = nb_path.parent / "logs"
logdir.mkdir(exist_ok=True)
log = logdir / f"cell_{cell_ix + 1:02d}.log"
header = (f"{'='*100}\ncell {cell_ix+1}  |  source {src_path.name}  |  "
          f"run {started:%Y-%m-%d %H:%M:%S} -> {datetime.now():%H:%M:%S} "
          f"({(datetime.now()-started).total_seconds():.1f}s)\n{'='*100}\n")
log.write_text(header + "".join(plain), encoding="utf-8")

n_err = sum(1 for o in outputs if o["output_type"] == "error")
print(f"\n[runner] cell {cell_ix+1}: {len(outputs)} outputs "
      f"({sum(1 for o in outputs if 'image/png' in o.get('data', {}))} figures, {n_err} errors) "
      f"-> {nb_path.name} + {log.relative_to(nb_path.parent)}")
sys.exit(1 if n_err else 0)
