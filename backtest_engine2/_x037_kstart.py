"""Start a persistent Jupyter kernel for the x037_fomc_overnight session.
Run in background; execute cells against it with _krun.py _x037_kernel.json <code.py>."""
import shutil, time
from pathlib import Path
from jupyter_client import KernelManager

OUT = Path(__file__).with_name("_x037_kernel.json")
NB_DIR = Path(__file__).with_name("notebooks") / "x037_fomc_overnight"   # cwd -> plots/ lands here
km = KernelManager(kernel_name="python3")
km.start_kernel(cwd=str(NB_DIR))
shutil.copy(km.connection_file, OUT)
print(f"KERNEL_READY {OUT}", flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    km.shutdown_kernel()
