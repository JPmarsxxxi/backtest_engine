"""eda_guard - data access that ENFORCES hygiene instead of asking for it.

Why this exists
---------------
Prose rules are advisory. An agent can write a plausible hygiene section without
opening a single file - and a checker that reads the output cannot tell. This
module makes the facts DERIVED rather than DECLARED: you say what you think the
data is, the loader reads what it actually is, and it REFUSES when the two
disagree.

Precedent in this repo: `data_hygiene.load_mid_panel` already refuses a
single-sided quote file rather than warning about it. This generalises that.

Usage
-----
    import eda_guard as G

    df = G.load(
        "data/ethusdt_metrics_5m.parquet",
        run_dir="notebooks/x102_eda_haiku",
        cell="cell_01",
        declare=dict(
            instrument="ETHUSDT perpetual",
            venue="Binance USD-M futures",
            time_col="t",
            columns={"count_long_short_ratio": "ratio",
                     "count_toptrader_long_short_ratio": "ratio"},
        ),
        use=["count_long_short_ratio"],
    )

`load` writes the ACCESS_LOG row and a machine-readable hygiene record itself,
from the real numbers. Nothing downstream has to trust a sentence.

What it enforces (raises HygieneError)
--------------------------------------
1. every column you declare must exist in the file
2. every column you USE must be declared, with a kind
3. kind "mid" requires both a bid and an ask column present in the file
4. nothing past the TRAIN bound is ever returned
5. a forward return may only be built on a price column declared trade_print or mid
6. a split may not be declared without a coverage census (see `coverage`)

What it cannot enforce - stated plainly
---------------------------------------
It checks what is computable from the bytes. It cannot tell you the idea is
wrong, that a citation is read backwards, or that the instrument label is a lie
when the timestamps happen to be consistent with it. It records the first
timestamp prominently so a human or judge can see a spot-vs-perp mismatch, but
it does not know listing dates.
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime

import pandas as pd

TRAIN_LO = pd.Timestamp("2017-08-18")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")

# what a column may be declared as
KINDS = {
    "trade_print",   # an executed trade price
    "bid", "ask", "mid", "indicative",
    "ratio", "rate", "count", "volume", "open_interest", "other",
}
PRICE_KINDS_FOR_RETURNS = {"trade_print", "mid"}


class HygieneError(RuntimeError):
    """Raised when a declaration is missing, incomplete, or contradicted by the data."""


# ----------------------------------------------------------------- internals

def _read(path: str, columns=None) -> pd.DataFrame:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.parquet")))
        if not files:
            raise HygieneError(f"{path}: directory holds no .parquet files")
        return pd.concat([pd.read_parquet(f, columns=columns) for f in files],
                         ignore_index=True)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_parquet(path, columns=columns)


def _monthly_nonnull(df: pd.DataFrame, cols, t) -> dict:
    out = {}
    idx = pd.to_datetime(df[t])
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce") if df[c].dtype == object else df[c]
        m = s.notna().groupby(idx.dt.to_period("M")).mean() * 100
        out[c] = {str(k): round(float(v), 2) for k, v in m.items()}
    return out


def _append(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


# --------------------------------------------------------------------- public

def load(path, run_dir, cell, declare, use=None,
         train_lo=TRAIN_LO, train_hi=TRAIN_HI, allow_empty=False, read_only_used=False):
    """Load a data file with an enforced hygiene declaration.

    `declare` must carry: instrument, venue, time_col, columns {name: kind}.
    `use` lists the columns this cell will actually compute on (defaults to all
    declared). Returns the frame sliced to [train_lo, train_hi].
    """
    for field in ("instrument", "venue", "time_col", "columns"):
        if not declare.get(field):
            raise HygieneError(
                f"declaration is missing '{field}'. State what the data IS before you read it."
            )
    declared = dict(declare["columns"])
    for col, kind in declared.items():
        if kind not in KINDS:
            raise HygieneError(f"column '{col}': kind '{kind}' is not one of {sorted(KINDS)}")

    use = list(use) if use else list(declared)
    undeclared = [c for c in use if c not in declared]
    if undeclared:
        raise HygieneError(f"columns used but never declared: {undeclared}")

    t = declare["time_col"]
    if read_only_used and str(path).endswith(".parquet") and os.path.isfile(path):
        # wide files (e.g. 1,000+ columns): read only the columns this cell USES plus the time column; declared columns
        # are still checked against the whole file's schema, so rule 1 below is unchanged
        import pyarrow.parquet as pq
        have = set(pq.ParquetFile(path).schema_arrow.names)
        raw = pd.read_parquet(path, columns=[c for c in dict.fromkeys(list(use) + [t]) if c in have])
    else:
        raw = _read(path)
        have = set(raw.columns)

    missing = [c for c in list(declared) + [t] if c not in have]
    if missing:
        raise HygieneError(
            f"{path}: declared columns absent from the file: {missing}. "
            f"present: {sorted(have)[:25]}"
        )

    # a midpoint is not something you may assert - both sides must exist
    if "mid" in declared.values():
        sides = {k for k in declared.values() if k in ("bid", "ask")}
        looks_like = [c for c in have if str(c).lower() in
                      ("bid", "ask", "bid_price", "ask_price", "best_bid", "best_ask")]
        if sides != {"bid", "ask"} and len(looks_like) < 2:
            raise HygieneError(
                f"{path}: a column is declared 'mid' but the file carries no bid and ask "
                f"to build one from. A midpoint may not be asserted."
            )

    raw[t] = pd.to_datetime(raw[t])
    if getattr(raw[t].dtype, "tz", None) is not None:
        raw[t] = raw[t].dt.tz_localize(None)

    full_lo, full_hi = raw[t].min(), raw[t].max()
    df = raw[(raw[t] >= train_lo) & (raw[t] <= train_hi)].copy()
    if df.empty and not allow_empty:
        raise HygieneError(f"{path}: nothing inside TRAIN {train_lo.date()}..{train_hi.date()}")
    if not df.empty and df[t].max() > train_hi:
        raise HygieneError(f"{path}: rows past the TRAIN bound survived the slice - refusing")

    monthly = _monthly_nonnull(df, use, t)
    overall = {c: round(float(pd.to_numeric(df[c], errors="coerce").notna().mean() * 100), 2)
               for c in use}

    rec = {
        "cell": cell, "path": path, "logged_at": datetime.now().isoformat(timespec="seconds"),
        "declared": {"instrument": declare["instrument"], "venue": declare["venue"],
                     "columns": declared},
        "derived": {
            "file_first_timestamp": str(full_lo), "file_last_timestamp": str(full_hi),
            "train_first": str(df[t].min()), "train_last": str(df[t].max()),
            "rows_in_train": int(len(df)),
            "nonnull_pct_overall": overall, "nonnull_pct_by_month": monthly,
        },
    }
    _append(os.path.join(run_dir, "HYGIENE.jsonl"), json.dumps(rec))
    _append(os.path.join(run_dir, "ACCESS_LOG.md"),
            f"| {cell} | {path} | {train_lo.date()} -> {train_hi.date()} | "
            f"realised {df[t].min()} .. {df[t].max()} | {len(df):,} rows | "
            f"file spans {full_lo.date()}..{full_hi.date()}; non-null "
            + ", ".join(f"{c} {overall[c]}%" for c in use) + " |")
    return df


def hygiene_records(run_dir) -> list:
    p = os.path.join(run_dir, "HYGIENE.jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def require_hygiene(run_dir, columns) -> dict:
    """Raise unless every named column has a hygiene record. Returns {col: kind}."""
    kinds = {}
    for rec in hygiene_records(run_dir):
        if "declared" in rec:                       # skip split records
            kinds.update(rec["declared"]["columns"])
    missing = [c for c in columns if c not in kinds]
    if missing:
        raise HygieneError(
            f"no hygiene record for {missing} - load them through eda_guard.load first"
        )
    return {c: kinds[c] for c in columns}


def coverage(df, columns, time_col="t", by="M") -> pd.DataFrame:
    """Per-column non-null percentage by period. A split must be declared from THIS,
    not from row counts of the file."""
    idx = pd.to_datetime(df[time_col]).dt.to_period(by)
    out = {}
    for c in columns:
        s = pd.to_numeric(df[c], errors="coerce") if df[c].dtype == object else df[c]
        out[c] = s.notna().groupby(idx).mean() * 100
    return pd.DataFrame(out).round(2)


def declare_split(run_dir, name_to_mask, df, columns, time_col="t",
                  min_usable=200, min_usable_pct=60.0, acknowledge_sparse=False):
    """Record an explore/confirm split, counting USABLE rows per slice - rows where the
    columns the claim depends on are actually present.

    Refuses a slice that is mostly empty for its own predictor. A row count alone is
    not enough: 20% of a large file is still a lot of rows, and a split declared on
    file rows rather than usable rows misstates the very thing it exists to balance.
    Pass `acknowledge_sparse=True` to proceed anyway - it is recorded, loudly.
    """
    require_hygiene(run_dir, columns)
    usable = df[columns].apply(
        lambda s: pd.to_numeric(s, errors="coerce")).notna().all(axis=1)
    rows = []
    for name, mask in name_to_mask.items():
        n_all, n_use = int(mask.sum()), int((mask & usable).sum())
        pct = round(100 * n_use / n_all, 2) if n_all else 0.0
        if n_use < min_usable:
            raise HygieneError(
                f"slice '{name}': only {n_use} usable rows for {columns} "
                f"({pct}% of {n_all}). A split may not be declared on rows where the "
                f"predictor is absent."
            )
        if pct < min_usable_pct and not acknowledge_sparse:
            raise HygieneError(
                f"slice '{name}': {columns} present on only {pct}% of its {n_all:,} rows "
                f"({n_use:,} usable). The split was declared on rows in the file, not on "
                f"rows where the predictor exists. Re-declare it on usable rows, choose a "
                f"column with coverage, or pass acknowledge_sparse=True to proceed on the "
                f"record."
            )
        rows.append({"slice": name, "rows": n_all, "usable_rows": n_use,
                     "usable_pct": pct, "sparse_acknowledged": bool(
                         pct < min_usable_pct and acknowledge_sparse)})
    tab = pd.DataFrame(rows)
    _append(os.path.join(run_dir, "HYGIENE.jsonl"),
            json.dumps({"split": tab.to_dict("records"), "columns": list(columns),
                        "logged_at": datetime.now().isoformat(timespec="seconds")}))
    return tab


def forward_return(run_dir, price, price_col, entry_lag, horizon, time_col="t"):
    """Build a forward return, refusing unless the price column is a trade print or a
    real mid. `entry_lag` and `horizon` are pandas offsets/Timedeltas."""
    kind = require_hygiene(run_dir, [price_col])[price_col]
    if kind not in PRICE_KINDS_FOR_RETURNS:
        raise HygieneError(
            f"'{price_col}' is declared '{kind}'. A forward return may only be built on "
            f"{sorted(PRICE_KINDS_FOR_RETURNS)} - never on one side of the book."
        )
    s = price.set_index(pd.to_datetime(price[time_col]))[price_col].astype(float)
    entry = s.reindex(s.index + pd.Timedelta(entry_lag))
    exit_ = s.reindex(s.index + pd.Timedelta(entry_lag) + pd.Timedelta(horizon))
    entry.index = exit_.index = s.index
    import numpy as np
    return np.log(exit_ / entry)
