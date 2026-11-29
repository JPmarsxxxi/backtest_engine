"""Re-export duka_mim/ and duka_wti_days/ into the flat convention data_hygiene expects.

data_hygiene.load_mid_panel reads {sym}_bid_1m.parquet + {sym}_ask_1m.parquet and RAISES if
either side is missing (data_hygiene.py:31-35). Keeping that helper on the path - rather than
writing our own loader beside it - is the point of PROTOCOL.md 6.

Our source files carry one price per minute per side (the minute CLOSE); the bi5 records do hold
open/high/low too but the puller discarded them. open/high/low are therefore written as NaN, not
back-filled from close: a copied value would be indistinguishable from measured data downstream.
Only *_c columns are real, and only those are used by this strategy.

Output: data/{sym}_bid_1m.parquet, data/{sym}_ask_1m.parquet
        columns: open_time, open, high, low, close
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")

# symbols already in the flat convention - do not touch
ALREADY_FLAT = {"eurusd", "gbpusd", "usdjpy", "audusd", "nzdusd", "usdcad", "usdchf"}


def frames_for(sym: str) -> pd.DataFrame | None:
    """Concatenate every source file for one paper symbol -> DataFrame[time, bid, ask]."""
    parts = []

    for f in sorted(glob.glob(str(D / "duka_mim" / sym / "*.parquet"))):
        df = pd.read_parquet(f)
        if len(df):
            parts.append(df[["time", "bid", "ask"]])

    if sym == "CL":  # per-day WTI files: DatetimeIndex, bid/ask/vb/va
        for f in sorted(glob.glob(str(D / "duka_wti_days" / "*.parquet"))):
            df = pd.read_parquet(f)
            if not len(df):
                continue
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "time"})
            parts.append(df[["time", "bid", "ask"]])

    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"], utc=True)
    return out.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def write_side(sym: str, df: pd.DataFrame, side: str) -> int:
    out = pd.DataFrame(
        {
            "open_time": df["time"],
            "open": np.nan,     # not measured - puller kept close only
            "high": np.nan,
            "low": np.nan,
            "close": df[side],
        }
    )
    out.to_parquet(D / f"{sym.lower()}_{side}_1m.parquet", index=False)
    return len(out)


def main() -> None:
    syms = sorted(p.name for p in (D / "duka_mim").iterdir() if p.is_dir())
    if "CL" not in syms:
        syms.append("CL")

    print(f"{'sym':<5}{'rows':>12}  {'range':<48}{'files'}")
    print("-" * 82)
    total = 0
    for sym in syms:
        if sym.lower() in ALREADY_FLAT:
            print(f"{sym:<5}{'-':>12}  already in flat convention, skipped")
            continue
        df = frames_for(sym)
        if df is None or df.empty:
            print(f"{sym:<5}{0:>12}  no source data")
            continue
        n = write_side(sym, df, "bid")
        write_side(sym, df, "ask")
        total += n
        rng = f"{df['time'].min()} -> {df['time'].max()}"
        print(f"{sym:<5}{n:>12,}  {rng:<48}{sym.lower()}_[bid|ask]_1m.parquet")
    print("-" * 82)
    print(f"{total:,} minute bars re-exported (open/high/low = NaN by design; close is measured)")


if __name__ == "__main__":
    main()
