"""Start a DETACHED persistent Jupyter kernel for the x048 VWAP-momentum-BTC arc and exit immediately.

Detached (own process group) so the kernel outlives this launcher, the shell, and the agent session —
state (loaded parquets, computed panels) persists across cells. cwd = the notebook folder so
cellplot's plots/ lands at notebooks/x048_vwap_momentum_btc/plots/ (PROTOCOL 5.1), not the repo root.

    python _x048_kstart.py                     # start (returns at once, prints PID)
    python _krun.py _x048_kernel.json <cell.py>
    python _x048_kstart.py --stop               # kill it
"""
import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

CONN = Path(__file__).with_name("_x048_kernel.json")
PIDF = Path(__file__).with_name("_x048_kernel.pid")
NB_DIR = Path(__file__).with_name("notebooks") / "x048_vwap_momentum_btc"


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

NB_DIR.mkdir(parents=True, exist_ok=True)

CONN.write_text(json.dumps({
    "shell_port": free_port(), "iopub_port": free_port(), "stdin_port": free_port(),
    "control_port": free_port(), "hb_port": free_port(),
    "ip": "127.0.0.1", "key": str(uuid.uuid4()), "transport": "tcp",
    "signature_scheme": "hmac-sha256", "kernel_name": "python3",
}, indent=1), encoding="utf-8")

DETACHED = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
log = open(Path(__file__).with_name("_x048_kernel.log"), "ab")
proc = subprocess.Popen(
    [sys.executable, "-m", "ipykernel_launcher", "-f", str(CONN)],
    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
    creationflags=DETACHED if os.name == "nt" else 0,
    start_new_session=(os.name != "nt"),
    cwd=str(NB_DIR),
)
PIDF.write_text(str(proc.pid))
print(f"KERNEL_READY {CONN}  pid={proc.pid} (detached)  cwd={NB_DIR}")
