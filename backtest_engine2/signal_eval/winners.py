"""Promotion (D53): only on the user's explicit say, into a new folder `<date>_<slug>`, never overwriting. Promotion never opens TEST,
never submits anything and never writes to the alpha log.
"""
from __future__ import annotations

import json
import os
import shutil

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .metrics import ECONOMICS_LINE, NO_PRICES_LINE

REQUIRED = ["idea", "universe", "freq", "answer_start_offset", "horizon", "signal", "rank_neutralise", "decay", "data_sha", "splits_sha256",
            "spec_sha256", "report_card", "deflated_score", "K", "tripwire", "selftest_status", "correlation_to_pool", "test_status"]


class PromotionError(RuntimeError):
    pass


def promote(root: str, date: str, slug: str, *, confirm: bool, card: dict, scores: pd.DataFrame, ic_series: pd.Series,
            notebook_path: str | None = None, handoff: dict | None = None) -> str:
    """Write the winner folder. `confirm` must be True: the user said so in this conversation."""
    if confirm is not True:
        raise PromotionError("promotion needs the user's explicit say (confirm=True); never auto-promote")
    miss = [k for k in REQUIRED if k not in card]
    if miss:
        raise PromotionError(f"alpha card is missing: {miss}")
    folder = os.path.join(root, f"{date}_{slug}")
    if os.path.exists(folder):
        raise PromotionError(f"{folder} exists; winner folders are never overwritten")
    os.makedirs(folder)
    t = pa.Table.from_pandas(scores)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), "spec_sha256": card["spec_sha256"]})
    pq.write_table(t, os.path.join(folder, "scores.parquet"))
    ic_series.rename("ic").to_frame().to_parquet(os.path.join(folder, "ic_series.parquet"))
    if notebook_path:
        shutil.copy(notebook_path, os.path.join(folder, "notebook.ipynb"))
    if handoff is not None:
        handoff["pnl"].to_frame("pnl").to_parquet(os.path.join(folder, "pnl.parquet"))
        handoff["positions"].to_parquet(os.path.join(folder, "positions.parquet"))
    lines = [f"# Alpha card: {slug}", ""]
    for k in REQUIRED:
        lines.append(f"- {k}: {json.dumps(card[k], default=str)}")
    lines += ["", NO_PRICES_LINE if handoff is None else "price hand-off ran: see pnl.parquet (label: quick score, not verdict)",
              ECONOMICS_LINE if handoff is None else "economics: see the price engine"]
    open(os.path.join(folder, "alpha_card.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return folder


def load_pool(root: str) -> dict:
    """The curated winners folder only: name -> dict(scores, ic)."""
    pool = {}
    if not os.path.isdir(root):
        return pool
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isfile(os.path.join(p, "scores.parquet")):
            pool[name] = dict(scores=pd.read_parquet(os.path.join(p, "scores.parquet")), ic=pd.read_parquet(os.path.join(p, "ic_series.parquet"))["ic"])
    return pool
