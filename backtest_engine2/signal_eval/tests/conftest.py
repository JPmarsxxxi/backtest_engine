import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))  # backtest_engine2 (package signal_eval)
sys.path.insert(0, str(HERE.parents[3]))  # backtest_engine (package backtest)

import json

import numpy as np
import pandas as pd
import pytest

from signal_eval.guard import Guard


@pytest.fixture
def splits_file(tmp_path):
    doc = {"slices": [
        {"name": "EXPLORE", "from": "2010-01-01", "to_exclusive": "2011-01-01", "sealed": False},
        {"name": "C1", "from": "2011-04-01", "to_exclusive": "2012-01-01", "sealed": False},
        {"name": "TEST", "from": "2012-04-01", "to_exclusive": "2013-01-01", "sealed": True},
    ]}
    p = tmp_path / "splits.json"
    p.write_text(json.dumps(doc))
    return p


@pytest.fixture
def guard(splits_file):
    return Guard(splits_file)


def fridays(lo, hi):
    return pd.date_range(lo, hi, freq="W-FRI")
