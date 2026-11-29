"""Merge the dedicated FX pulls into the paper-symbol files written by _mim_export.py.

The two sources cover different periods of the same instrument:
  {sym}_[bid|ask]_1m.parquet   - from duka_mim salvage, wide but scattered years, close only
  {pair}_[bid|ask]_1m.parquet  - dedicated pull, contiguous 2023-2026, full OHLC

Union them on open_time so each currency gets maximum coverage. Where both sources hold the same
minute the dedicated pull wins, because it carries real open/high/low rather than NaN.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

D = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")

# paper symbol -> dedicated pull basename
PAIRS = {
    "ec": "eurusd", "bp": "gbpusd", "jy": "usdjpy", "ad": "audusd",
    "nz": "nzdusd", "cd": "usdcad", "sf": "usdchf",
}
COLS = ["open_time", "open", "high", "low", "close"]


def merge_side(sym: str, pair: str, side: str) -> tuple[int, int, int]:
    f_sym = D / f"{sym}_{side}_1m.parquet"
    f_pair = D / f"{pair}_{side}_1m.parquet"
    if not f_pair.exists():
        return 0, 0, 0

    pair_df = pd.read_parquet(f_pair)
    pair_df["open_time"] = pd.to_datetime(pair_df["open_time"], utc=True)
    pair_df = pair_df.reindex(columns=COLS)

    if f_sym.exists():
        sym_df = pd.read_parquet(f_sym)
        sym_df["open_time"] = pd.to_datetime(sym_df["open_time"], utc=True)
        sym_df = sym_df.reindex(columns=COLS)
    else:
        sym_df = pd.DataFrame(columns=COLS)

    n_sym, n_pair = len(sym_df), len(pair_df)
    # dedicated pull first => keep='first' prefers it on collisions (it has real OHLC)
    out = (
        pd.concat([pair_df, sym_df], ignore_index=True)
        .drop_duplicates("open_time", keep="first")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    out.to_parquet(f_sym, index=False)
    return n_sym, n_pair, len(out)


def main() -> None:
    print(f"{'sym':<5}{'pair':<9}{'salvage':>11}{'dedicated':>11}{'merged':>11}   range")
    print("-" * 90)
    for sym, pair in PAIRS.items():
        n_sym, n_pair, n_out = merge_side(sym, pair, "bid")
        merge_side(sym, pair, "ask")
        if n_out == 0:
            print(f"{sym.upper():<5}{pair:<9}{'-':>11}{'-':>11}{'-':>11}   no dedicated file")
            continue
        t = pd.to_datetime(pd.read_parquet(D / f"{sym}_bid_1m.parquet")["open_time"], utc=True)
        gain = n_out - max(n_sym, n_pair)
        print(
            f"{sym.upper():<5}{pair:<9}{n_sym:>11,}{n_pair:>11,}{n_out:>11,}"
            f"   {t.min().date()} -> {t.max().date()}  (+{gain:,} vs best single)"
        )


if __name__ == "__main__":
    main()
