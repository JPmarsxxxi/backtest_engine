"""Lets the tests run from this folder or from backtest_engine2: both packages must import."""
import sys
from pathlib import Path

_ENGINE2 = str(Path(__file__).resolve().parent.parent)
if _ENGINE2 not in sys.path:
    sys.path.insert(0, _ENGINE2)
