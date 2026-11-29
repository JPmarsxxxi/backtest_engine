"""Persistent Jupyter kernel for the x044_flow_imbalance session.
Run in background; execute cells against it with:
    python _krun.py _x044_kernel.json <code.py> [timeout_s]
State persists between calls, so Cell 4's 12-minute engine run happens ONCE.
cwd is the notebook folder so cellplot's plots/ lands in the right place."""
import shutil, time
from pathlib import Path
from jupyter_client import KernelManager

OUT = Path(__file__).with_name("_x044_kernel.json")
NB_DIR = Path(__file__).with_name("notebooks") / "x044_flow_imbalance"
km = KernelManager(kernel_name="python3")
km.start_kernel(cwd=str(NB_DIR))
shutil.copy(km.connection_file, OUT)
print(f"KERNEL_READY {OUT}", flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    km.shutdown_kernel()
