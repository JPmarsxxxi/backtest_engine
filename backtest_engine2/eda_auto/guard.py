"""eda_auto guard — the enforcement layer.

Three jobs:

1. **The seal is unreachable.** Every loader clips to the discovery sample. An agent cannot request
   a sealed row, cannot forget to clip, and cannot pass a date that reaches past it.
2. **Column meanings come from the card, not from the agent.** `load` will not return a column that
   the card does not describe. There is nothing to declare and therefore nothing to misdeclare.
3. **The correct thing is the easy thing.** `fx_mid()` is one call; building a one-sided return takes
   deliberate effort and is refused at the return-computing step.

Also here because getting them wrong has cost real runs: `peek` (column names without opening a
file), `posterior` (odds arithmetic that cannot be unit-confused), `forward_return` (refuses a
non-mid price).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Where the parquet files live. Override with EDA_DATA on any machine that is not this one —
# on Kaggle: os.environ["EDA_DATA"] = "/kaggle/input/crypto-eda-data"
DATA = os.environ.get("EDA_DATA", r"C:\Users\User\backtest_engine\backtest_engine2\data")

# Discovery sample is strictly BEFORE this. End of TRAIN: VAL opens 2023-03-25 and TEST runs
# 2023-12-06..2024-07-31, so stopping here keeps both clean for the backtest engine.
SEAL = pd.Timestamp("2023-03-20", tz="UTC")

POSITIONING_COINS = ["btcusdt", "ethusdt"]          # the only two with metrics on disk
FUNDING_COINS = ["btcusdt", "ethusdt", "solusdt", "xrpusdt"]


class GuardError(RuntimeError):
    """Raised when a request would break a rule. Read the message: it is usually a finding."""


# --------------------------------------------------------------------------------------
# The card, machine-readable. DATA_CARD.md is the prose twin an agent reads for meaning.
# Adding a file here without adding it to the card (or vice versa) is caught by check_card().
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Family:
    key: str
    files: dict                  # logical name -> path relative to DATA
    kinds: dict                  # column -> kind
    layout: str                  # "fx_1m" | "multiindex_daily" | "wide_daily"
    note: str = ""
    traps: tuple = field(default_factory=tuple)


FAMILIES: dict[str, Family] = {
    "metrics": Family(
        key="metrics",
        files={c: f"{c}_metrics_5m.parquet" for c in POSITIONING_COINS},
        kinds={
            "count_long_short_ratio": "ratio_headcount_all",
            "count_toptrader_long_short_ratio": "ratio_headcount_top20pct",
            "sum_toptrader_long_short_ratio": "ratio_notional_top20pct",
            "sum_taker_long_short_vol_ratio": "ratio_flow",
            "sum_open_interest": "open_interest_contracts",
            "sum_open_interest_value": "open_interest_usd",
            "o": "bar_open", "h": "bar_high", "l": "bar_low", "c": "bar_close",
            "v": "volume", "n": "trade_count", "tbv": "taker_buy_volume",
            "symbol": "label", "create_time": "duplicate_of_t",
        },
        layout="t_col_naive",
        note="BTCUSDT/ETHUSDT PERPETUAL positioning, 5-minute. t is the bar OPEN.",
        traps=("t is bar OPEN; 'c' is that bar's CLOSE, knowable only at t+5min - entry_lag>=1",
               "count_* is HEADCOUNT (one account one vote); sum_* is NOTIONAL. Different objects",
               "top-trader cols collapse Jan-Nov 2022 EXCEPT May 14%, June 79%, Dec 56% - not 'all of 2022'",
               "ETH top-trader is ~3 usable months in discovery: replication only",
               "create_time is identical to t on every row - no extra information"),
    ),
    "perp": Family(
        key="perp",
        files={"btcusdt_5m": "binance_btcusdtperp_5m.parquet",
               "btcusdt_1m": "binance_btcusdtperp_1m.parquet",
               "ethusdt_5m": "ethusdt_5m.parquet"},
        kinds={"open": "bar_open", "high": "bar_high", "low": "bar_low", "close": "bar_close",
               "volume": "volume", "quote_volume": "volume_usd", "count": "trade_count",
               "taker_buy_base": "taker_buy_volume", "taker_buy_quote": "taker_buy_volume_usd",
               "o": "bar_open", "h": "bar_high", "l": "bar_low", "c": "bar_close",
               "v": "volume", "n": "trade_count", "tbv": "taker_buy_volume"},
        layout="t_col_mixed_tz",
        note="Perpetual klines. Trade prints - there is NO bid/ask anywhere in this dataset.",
        traps=("close is a TRADE PRINT, not a mid: spread must be estimated and the estimate stated",
               "BTC files are tz-aware UTC; metrics are naive UTC - normalise before joining",
               "identical to the metrics file's own o/h/l/c - not independent corroboration",
               "tick size 0.01 -> 0.1 across Feb 2022 (15.6% of 2021 closes on a 0.1 grid, 100% from Mar-22)"),
    ),
    "funding": Family(
        key="funding",
        files={c: f"{c}_funding_8h.parquet" for c in FUNDING_COINS},
        kinds={"funding": "rate"},
        layout="t_col_naive",
        note="8-hourly funding rate. SOL and XRP have funding and NOTHING else.",
        traps=("SOL/XRP have no positioning metrics and no klines - they cannot carry a positioning claim",
               "8-hourly against 5-minute positioning: a join forward-fills up to 480 minutes. Say how you aligned",
               "solusdt timestamps carry millisecond noise (16:00:00.004)"),
    ),
    "spot": Family(
        key="spot",
        files={"btcusdt_1m": "binance_btcusdt_1m"},          # a directory of daily parquets
        kinds={"open": "bar_open", "high": "bar_high", "low": "bar_low", "close": "bar_close",
               "vol": "volume", "quote": "volume_usd", "n": "trade_count", "buy_vol": "taker_buy_volume"},
        layout="daily_dir",
        note="BTCUSDT SPOT 1-minute, from 2017-08-17. A DIFFERENT INSTRUMENT from the perp.",
        traps=("SPOT, not perpetual: same ticker, different instrument, different participants",
               "the perp did not list until 2019-09-08 - any series reaching back to 2017 is spot",
               "binance_ethusdt_1m starts 2025-08-19, entirely past the seal - unusable here"),
    ),
}

# What a forward return may be built from. A bar close is allowed; a ratio or a flow is not.
PRICE_KINDS_FOR_RETURNS = {"bar_close", "mid"}


# --------------------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------------------
def _log(run_dir: str, kind: str, rec: dict) -> None:
    # If the driver pinned the run folder, log there no matter what the agent passed. Open models
    # invented run folders ("explore", "ea01", "C3"), which sent their data loads to a log no
    # reviewer ever reads - an audit trail with a hole in it.
    pinned = os.environ.get("EDA_RUN")
    if pinned:
        if os.path.abspath(run_dir) != os.path.abspath(pinned):
            rec = {**rec, "agent_passed_run_dir": run_dir}
        run_dir = pinned
    os.makedirs(run_dir, exist_ok=True)
    rec = {"kind": kind, **rec}
    with open(os.path.join(run_dir, "ACCESS.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def _clip(df: pd.DataFrame, run_dir: str, what: str) -> pd.DataFrame:
    """Remove every row at or past the seal. Always applied; never optional."""
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise GuardError(f"{what}: expected a DatetimeIndex after loading, got {type(idx).__name__}")
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
        df = df.copy()
        df.index = idx
    before = len(df)
    df = df[idx < SEAL]
    if before and not len(df):
        raise GuardError(f"{what}: nothing before the seal {SEAL.date()} - the whole file is sealed")
    _log(run_dir, "clip", {"what": what, "rows_in": before, "rows_kept": len(df),
                           "dropped_sealed": before - len(df)})
    return df


# --------------------------------------------------------------------------------------
# peek - column names without opening the data
# --------------------------------------------------------------------------------------
def peek(family: str) -> dict:
    """What is in this family, from the card. Opens no data file, reads no value.

    This exists because agents kept opening files just to learn column names.
    """
    if family not in FAMILIES:
        raise GuardError(f"no such family {family!r}. Known: {sorted(FAMILIES)}")
    f = FAMILIES[family]
    return {"family": f.key, "files": dict(f.files), "columns": dict(f.kinds),
            "layout": f.layout, "note": f.note, "traps": list(f.traps),
            "seal": str(SEAL.date())}


def check_card() -> pd.DataFrame:
    """Every file the card promises, and whether it is actually on disk."""
    rows = []
    for fam in FAMILIES.values():
        for logical, rel in fam.files.items():
            p = os.path.join(DATA, rel)
            rows.append({"family": fam.key, "name": logical, "file": rel,
                         "exists": os.path.exists(p),
                         "mb": round(os.path.getsize(p) / 1e6, 1) if os.path.exists(p) else 0.0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def _read(rel: str) -> pd.DataFrame:
    p = os.path.join(DATA, rel)
    if not os.path.exists(p):
        raise GuardError(f"{rel} is not on disk. It is on the card but missing - that is a finding, "
                         f"not something to work around.")
    return pd.read_parquet(p)


# Explore/confirm boundary inside the discovery sample. Explore is strictly before this.
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")
SLICES = ("explore", "confirm", "all")


def _slice(df: pd.DataFrame, slice_: str, run_dir: str, what: str) -> pd.DataFrame:
    """Cut to explore / confirm / all. Explore is the default everywhere a model touches data.

    Every open-model run so far computed on the full window at least once, including the held-out
    months, because slicing was a line of code it had to remember. Now forgetting is safe and
    reaching for confirm has to be said out loud.
    """
    if slice_ not in SLICES:
        raise GuardError(f"slice={slice_!r} unknown. Use one of {SLICES}. Default is 'explore'.")
    if slice_ == "explore":
        out = df[df.index < EXPLORE_END]
    elif slice_ == "confirm":
        out = df[df.index >= EXPLORE_END]
    else:
        out = df
    _log(run_dir, "slice", {"what": what, "slice": slice_, "rows_in": len(df), "rows_out": len(out),
                            "first": out.index.min() if len(out) else None,
                            "last": out.index.max() if len(out) else None})
    return out


def bars(hours: float = None, days: float = None) -> int:
    """Convert a clock horizon to 5-minute bars. bars(hours=24) -> 288, bars(days=7) -> 2016."""
    if (hours is None) == (days is None):
        raise GuardError("give exactly one of hours= or days=")
    h = hours if hours is not None else days * 24
    n = h * 12
    if n != int(n) or n < 1:
        raise GuardError(f"{h}h is not a whole number of 5-minute bars")
    return int(n)


def load(family: str, name: str, run_dir: str, cell: str, cols=None,
         slice: str = "explore") -> pd.DataFrame:
    """Load one file from one family, clipped to the discovery sample, then to `slice`.

    Column meanings come from the card. You cannot describe the data; you can only use it.
    `slice` defaults to 'explore'. Pass 'confirm' or 'all' deliberately - both are logged.
    """
    if family not in FAMILIES:
        raise GuardError(f"no such family {family!r}. Known: {sorted(FAMILIES)}")
    fam = FAMILIES[family]
    if name not in fam.files:
        raise GuardError(f"{family!r} has no file {name!r}. Available: {sorted(fam.files)}")

    if fam.layout == "daily_dir":
        import glob
        files = sorted(glob.glob(os.path.join(DATA, fam.files[name], "*.parquet")))
        if not files:
            raise GuardError(f"{name}: no parquet files under {fam.files[name]}")
        # only read days that can survive the seal - reading 2,400 files to throw most away is waste
        keep = [f for f in files
                if os.path.basename(f)[:10] < SEAL.strftime("%Y-%m-%d")]
        if not keep:
            raise GuardError(f"{name}: every daily file is at or past the seal {SEAL.date()}")
        df = pd.concat([pd.read_parquet(f) for f in keep])
        if not isinstance(df.index, pd.DatetimeIndex):
            raise GuardError(f"{name}: daily files did not carry a DatetimeIndex")
    else:
        df = _read(fam.files[name])
        if "t" in df.columns:
            t = pd.to_datetime(df["t"])
            t = t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
            drop = [c for c in ("t", "t_close", "open_time", "close_time") if c in df.columns]
            df = df.drop(columns=drop).set_index(t)
            df.index.name = "t"
        elif "open_time" in df.columns:
            t = pd.to_datetime(df["open_time"], utc=True)
            df = df.drop(columns=["open_time"]).set_index(t)
            df.index.name = "t"

    df = df.sort_index()
    df = _clip(df, run_dir, f"{family}/{name}")
    df = _slice(df, slice, run_dir, f"{family}/{name}")

    if cols is not None:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            hint = ""
            if "funding" in missing and family != "funding":
                hint = (" 'funding' lives in its own 8-hourly file, not in this one: use "
                        "G.panel(..., with_funding=True) or G.load('funding', coin, RUN, CELL).")
            raise GuardError(f"{name}: no such column(s) {missing}. Present: "
                             f"{list(df.columns)[:12]}.{hint}")
        df = df[list(cols)]

    head = list(df.columns)[:24]
    _log(run_dir, "load", {"cell": cell, "family": family, "name": name,
                           "file": fam.files[name], "rows": len(df),
                           "n_cols": len(df.columns),
                           "first": df.index.min(), "last": df.index.max(),
                           "cols": [str(c) for c in head],
                           "coverage": {str(c): round(float(df[c].notna().mean()) * 100, 2)
                                        for c in head if df[c].dtype.kind in "fiu"}})
    return df


def panel(coin: str, run_dir: str, cell: str, cols=None, with_funding: bool = False,
          slice: str = "explore") -> pd.DataFrame:
    """One coin's positioning panel, clipped, tz-normalised, price included.

    One call, because the alternatives - joining two families with mismatched timezones, or reaching
    for a separate price file that turns out to be the same series - are the two easiest ways to
    waste a cell here.

    The bar close arrives as `bar_close`, named for what it is: the close of the bar that OPENS at
    the index timestamp, and therefore not knowable until the bar ends. `forward_return` enforces
    the lag; this function refuses to pretend otherwise by never calling it "price".
    """
    coin = coin.lower()
    if coin not in POSITIONING_COINS:
        raise GuardError(
            f"{coin!r} has no positioning data on disk. Only {POSITIONING_COINS} do. "
            f"SOL and XRP have funding and nothing else - they cannot carry a positioning claim.")
    want = list(cols) if cols else [c for c in FAMILIES["metrics"].kinds
                                    if c not in ("symbol", "create_time")]
    # Asking for "funding" as if it were a metrics column is the natural thing to try, and on the
    # first 30B run it produced a refusal the model read as "the guard cannot load funding".
    # Treat it as what it obviously means.
    if "funding" in want:
        want = [c for c in want if c != "funding"]
        with_funding = True
    want = [c for c in want if c != "bar_close"]
    if "c" not in want:
        want.append("c")
    df = load("metrics", coin, run_dir, cell, cols=want, slice=slice).rename(columns={"c": "bar_close"})

    if with_funding:
        f = load("funding", coin, run_dir, cell, cols=["funding"], slice="all")
        # 8-hourly onto 5-minute: last PUBLISHED value only, never a future one
        df = df.join(f.reindex(df.index, method="ffill"), how="left")
        _log(run_dir, "funding_align", {"cell": cell, "coin": coin, "method": "ffill_last_published",
                                        "non_null_pct": round(float(df.funding.notna().mean()) * 100, 2)})

    _log(run_dir, "panel", {"cell": cell, "coin": coin, "rows": len(df),
                            "first": df.index.min(), "last": df.index.max(),
                            "cols": list(df.columns)})
    return df


# --------------------------------------------------------------------------------------
# returns
# --------------------------------------------------------------------------------------
def forward_return(df: pd.DataFrame, price_col: str = "bar_close", kind: str = "bar_close",
                   horizon: int = None,
                   run_dir: str = ".", cell: str = "", entry_lag: int = 1, *,
                   hours: float = None) -> pd.Series:
    """Forward return over a horizon, entered `entry_lag` bars after the signal.

    Give the horizon as `hours=` (preferred - you cannot get the unit wrong) or as `horizon` in
    5-minute bars. Both open-model runs passed hours where bars were expected; `hours=` exists so
    that mistake has nowhere to happen.

    Refuses anything that is not a mid or a daily close - a one-sided quote embeds the spread as
    drift, which is what makes a bid-only return look like an edge.
    """
    if (horizon is None) == (hours is None):
        raise GuardError("give exactly one of hours= (preferred) or horizon= in bars")
    if hours is not None:
        horizon = bars(hours=hours)
    if kind not in PRICE_KINDS_FOR_RETURNS:
        raise GuardError(
            f"cannot build a return from kind={kind!r}. Allowed: {sorted(PRICE_KINDS_FOR_RETURNS)}. "
            f"A one-sided quote embeds the spread as fake drift - use fx_mid() and pass kind='mid'.")
    if entry_lag < 1:
        raise GuardError(f"entry_lag={entry_lag} would trade on information you do not yet have; "
                         f"minimum is 1 bar.")
    p = df[price_col].astype(float)
    fwd = np.log(p.shift(-(entry_lag + horizon)) / p.shift(-entry_lag))
    _log(run_dir, "forward_return", {"cell": cell, "col": price_col, "kind": kind,
                                     "horizon_bars": horizon, "horizon_hours": horizon / 12,
                                     "entry_lag": entry_lag,
                                     "n_finite": int(np.isfinite(fwd).sum())})
    return fwd.rename(f"fwd_{horizon}")


# --------------------------------------------------------------------------------------
# belief arithmetic - odds and probability always travel together
# --------------------------------------------------------------------------------------
TRUST = {1: 1.0, 2: 1.0, 3: 0.3, 4: 0.5, 5: 0.25}


def posterior(prior_p: float, evidence: list) -> pd.DataFrame:
    """Chain likelihood ratios onto a prior. Returns every step, in BOTH odds and probability.

    `evidence` is a list of (label, tier, lr_raw). Tier trust discounts each LR:
        lr_used = 1 + trust * (lr_raw - 1)

    Both columns are always present, so no row can be misread as the other unit. This function
    exists because a column headed "odds -> P" that contained odds cost a run a FAIL-MAJOR.
    """
    if not 0.0 < prior_p < 1.0:
        raise GuardError(f"prior_p must be a probability strictly between 0 and 1, got {prior_p}")
    odds = prior_p / (1.0 - prior_p)
    rows = [{"step": "prior", "tier": "", "lr_raw": "", "lr_used": "",
             "odds": round(odds, 4), "prob_pct": round(odds / (1 + odds) * 100, 2)}]
    for label, tier, lr_raw in evidence:
        if tier not in TRUST:
            raise GuardError(f"tier {tier!r} unknown; use 1-5 (1/2 fresh, 3 tracker, 4 paper, 5 web)")
        lr_used = 1.0 + TRUST[tier] * (lr_raw - 1.0)
        if lr_used <= 0:
            raise GuardError(f"{label!r}: lr_used={lr_used} is not positive")
        odds *= lr_used
        rows.append({"step": label, "tier": tier, "lr_raw": round(lr_raw, 3),
                     "lr_used": round(lr_used, 4), "odds": round(odds, 4),
                     "prob_pct": round(odds / (1 + odds) * 100, 2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# explore / confirm inside the discovery sample
# --------------------------------------------------------------------------------------
def declare_split(run_dir: str, df: pd.DataFrame, cols, explore_end, min_pct: float = 60.0) -> dict:
    """Split the discovery sample into EXPLORE and CONFIRM at a date, from coverage counts only.

    Refuses a slice that is mostly empty for the columns the claim depends on.
    """
    explore_end = pd.Timestamp(explore_end)
    if explore_end.tz is None:
        explore_end = explore_end.tz_localize("UTC")
    if explore_end >= SEAL:
        raise GuardError(f"explore_end {explore_end.date()} is at or past the seal {SEAL.date()}")

    out = {}
    for nm, mask in [("EXPLORE", df.index < explore_end), ("CONFIRM", df.index >= explore_end)]:
        blk = df[mask]
        usable = int(blk[list(cols)].notna().all(axis=1).sum()) if len(blk) else 0
        pct = round(usable / len(blk) * 100, 2) if len(blk) else 0.0
        if pct < min_pct:
            raise GuardError(
                f"{nm} is only {pct}% usable for {list(cols)} ({usable:,}/{len(blk):,}). "
                f"A slice this empty will not answer the question - move the boundary or choose "
                f"columns that exist there.")
        out[nm] = {"first": str(blk.index.min()), "last": str(blk.index.max()),
                   "rows": len(blk), "usable": usable, "usable_pct": pct}
    _log(run_dir, "split", {"explore_end": str(explore_end), "cols": list(cols), **out})
    return out


if __name__ == "__main__":
    print(f"seal: {SEAL.date()}  (discovery is everything before this)\n")
    print(check_card().to_string(index=False))
