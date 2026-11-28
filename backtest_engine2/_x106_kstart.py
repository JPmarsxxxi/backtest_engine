"""Start a DETACHED persistent Jupyter kernel for the x106 F8 premium-crowding walkthrough and exit immediately.

Why detached: the previous version (and _mm_kstart.py) held the kernel as a child process and slept
forever, so anything that killed the launcher killed the kernel and every variable in it. This spawns
the kernel in its own process group, writes the connection file, and returns — the kernel then
outlives this script, the shell, and the agent session.

    python _x106_kstart.py                     # start (returns at once, prints PID)
    python _krun.py _x106_kernel.json <cell.py>
    python _x106_kstart.py --stop              # kill it
"""
import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

CONN = Path(__file__).with_name("_x106_kernel.json")
PIDF = Path(__file__).with_name("_x106_kernel.pid")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def stop():
    if PIDF.exists():
        pid = int(PIDF.read_text().strip())
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True)
        PIDF.unlink()
        print(f"stopped kernel pid {pid}")
    else:
        print("no pid file; nothing to stop")


if "--stop" in sys.argv:
    stop()
    raise SystemExit(0)

if PIDF.exists():          # don't leak a second kernel on top of a live one
    stop()

CONN.write_text(json.dumps({
    "shell_port": free_port(), "iopub_port": free_port(), "stdin_port": free_port(),
    "control_port": free_port(), "hb_port": free_port(),
    "ip": "127.0.0.1", "key": str(uuid.uuid4()), "transport": "tcp",
    "signature_scheme": "hmac-sha256", "kernel_name": "python3",
}, indent=1), encoding="utf-8")

DETACHED = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
log = open(Path(__file__).with_name("_x106_kernel.log"), "ab")
proc = subprocess.Popen(
    [sys.executable, "-m", "ipykernel_launcher", "-f", str(CONN)],
    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
    creationflags=DETACHED if os.name == "nt" else 0,
    start_new_session=(os.name != "nt"),
    cwd=str(Path(__file__).parent),
)
PIDF.write_text(str(proc.pid))
print(f"KERNEL_READY {CONN}  pid={proc.pid} (detached)")
