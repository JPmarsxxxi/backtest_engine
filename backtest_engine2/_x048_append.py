"""Append a cell's SOURCE to the x048 VWAP-momentum-BTC notebook (outputs live in plots/ + transcript)."""
import json, sys, uuid
from pathlib import Path
NB = Path(__file__).parent / "notebooks" / "x048_vwap_momentum_btc" / "x048_vwap_momentum_btc.ipynb"
SRC = Path(sys.argv[1])
if not NB.exists():
    NB.write_text(json.dumps({"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3",
        "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}, indent=1),
        encoding="utf-8")
nb = json.loads(NB.read_text(encoding="utf-8"))
nb["cells"].append({"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
                    "metadata": {}, "outputs": [],
                    "source": SRC.read_text(encoding="utf-8").splitlines(keepends=True)})
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Appended {SRC.name}. Notebook now has {len(nb['cells'])} cells.")
