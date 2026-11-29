"""Pull Dukascopy 1-min BID+ASK for the market-intraday-momentum universe.

29 instruments mapped to the Baltussen/Da/Lammers/Martens (2020) paper universe:
14 equity indices, 7 commodities, 8 currencies. Bond futures are not available
on Dukascopy and remain a gap (see spec.json trading_universe_note).

Both sides are pulled because PROTOCOL.md §6 forbids computing signal returns on
one-sided quotes; the mid is built at load time from bid/ask.

Output: data/duka_mim/{PAPER_SYM}/{YEAR}.parquet  (resumable - existing years skipped)
Columns: time (UTC), bid, ask, vb, va

Prices are stored divided by a per-instrument point divisor. The strategy uses only
return ratios (P1/P2 - 1), which are scale-invariant, so the divisor is cosmetic.
"""
from __future__ import annotations

import lzma
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

BASE = "https://datafeed.dukascopy.com/datafeed"
OUT = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data\duka_mim")
END = pd.Timestamp("2026-08-14")
WORKERS = 3
RETRIES = 5

# paper symbol -> (dukascopy instrument, point divisor, first available year)
# First-available years measured by _mim_coverage.py, which distinguishes an
# authoritative 404 from a transient failure. Do not replace with a global start:
# FX and the precious metals reach back to 2003, the equity indices do not.
# PA/PL (XPDCMDUSD/XPTCMDUSD) are excluded - no history before 2019.
SYMBOLS = {
    # --- equity index (14 of the paper's 17) ---
    "ES": ("USA500IDXUSD", 1e3, 2011),
    "NQ": ("USATECHIDXUSD", 1e3, 2011),
    "YM": ("USA30IDXUSD", 1e3, 2013),
    "ER": ("USSC2000IDXUSD", 1e3, 2018),
    "DA": ("DEUIDXEUR", 1e3, 2013),
    "XX": ("EUSIDXEUR", 1e3, 2011),
    "CF": ("FRAIDXEUR", 1e3, 2011),
    "FT": ("GBRIDXGBP", 1e3, 2011),
    "EN": ("JPNIDXJPY", 1e3, 2011),
    "XP": ("AUSIDXAUD", 1e3, 2013),
    "IB": ("ESPIDXEUR", 1e3, 2012),
    "SW": ("CHEIDXCHF", 1e3, 2011),
    "EO": ("NLDIDXEUR", 1e3, 2013),
    "II": ("ITAIDXEUR", 1e3, 2010),
    # --- commodity (5 of the paper's 21) ---
    "GC": ("XAUUSD", 1e3, 2003),
    "SV": ("XAGUSD", 1e3, 2003),
    "HG": ("COPPERCMDUSD", 1e3, 2012),
    "CL": ("LIGHTCMDUSD", 1e3, 2011),
    "NG": ("GASCMDUSD", 1e3, 2012),
    # --- currency (8 of 8) ---
    "AD": ("AUDUSD", 1e5, 2003),
    "BP": ("GBPUSD", 1e5, 2003),
    "CD": ("USDCAD", 1e5, 2003),
    "EC": ("EURUSD", 1e5, 2003),
    "JY": ("USDJPY", 1e3, 2003),
    "ME": ("USDMXN", 1e5, 2007),
    "NZ": ("NZDUSD", 1e5, 2003),
    "SF": ("USDCHF", 1e5, 2003),
}

COLS = ["sec", "open", "close", "low", "high", "vol"]


class TransientError(Exception):
    """Network/rate-limit failure. Never to be recorded as 'no data'."""


def fetch_side(client: httpx.Client, instrument: str, side: str, day: pd.Timestamp):
    """DataFrame[sec, close, vol], or None if the day is genuinely absent.

    Raises TransientError when the request could not be resolved - the caller must
    NOT treat that as missing history. Conflating the two is what poisoned the
    first run: rate-limited days were written as permanent empty markers.
    """
    url = (
        f"{BASE}/{instrument}/{day.year}/{day.month - 1:02d}/{day.day:02d}"
        f"/{side}_candles_min_1.bi5"
    )
    for attempt in range(RETRIES):
        try:
            r = client.get(url)
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None                      # authoritative: no such day
        if r.status_code != 200:
            time.sleep(2 * (attempt + 1))
            continue
        if not r.content:
            return None                      # authoritative: closed/empty day
        try:
            raw = lzma.decompress(r.content)
        except lzma.LZMAError:
            return None
        n = len(raw) // 24
        if n == 0:
            return None
        recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
        df = pd.DataFrame(recs, columns=COLS)
        df = df[df["vol"] > 0]
        return df[["sec", "close", "vol"]] if not df.empty else None
    raise TransientError(f"{instrument} {side} {day.date()}")


def fetch_day(client: httpx.Client, instrument: str, divisor: float, day: pd.Timestamp):
    """Merge BID and ASK for one day. Returns None unless BOTH sides are present.

    Propagates TransientError so the year is left unwritten and retried later.
    """
    bid = fetch_side(client, instrument, "BID", day)
    ask = fetch_side(client, instrument, "ASK", day)
    if bid is None or ask is None:
        return None
    m = bid.merge(ask, on="sec", how="inner", suffixes=("_b", "_a"))
    if m.empty:
        return None
    out = pd.DataFrame(
        {
            "time": day.tz_localize("UTC") + pd.to_timedelta(m["sec"], unit="s"),
            "bid": m["close_b"] / divisor,
            "ask": m["close_a"] / divisor,
            "vb": m["vol_b"],
            "va": m["vol_a"],
        }
    )
    return out


def pull_instrument(paper_sym: str, instrument: str, divisor: float, first_year: int) -> None:
    """Pull one instrument. A year is written only when every day resolved cleanly.

    If any day raised TransientError the year is skipped entirely and left absent,
    so the next run retries it. Partial or failure-contaminated years are never
    persisted - a truncated panel would silently backtest a different sample.
    """
    dest = OUT / paper_sym
    dest.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=45, limits=httpx.Limits(max_connections=WORKERS))

    for year in range(first_year, END.year + 1):
        f = dest / f"{year}.parquet"
        if f.exists():
            continue
        hi = min(END, pd.Timestamp(f"{year}-12-31"))
        days = [
            d for d in pd.date_range(pd.Timestamp(f"{year}-01-01"), hi, freq="D")
            if d.weekday() < 5
        ]
        if not days:
            continue

        try:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                frames = list(
                    pool.map(lambda d: fetch_day(client, instrument, divisor, d), days)
                )
        except TransientError as e:
            print(f"  {paper_sym} {year}: SKIPPED (transient: {e}) - will retry", flush=True)
            continue

        frames = [x for x in frames if x is not None]
        if not frames:
            print(f"  {paper_sym} {year}: genuinely empty", flush=True)
            continue

        out = pd.concat(frames, ignore_index=True).sort_values("time")
        out.to_parquet(f, index=False)
        print(f"  {paper_sym} {year}: {len(out):>7,} bars / {len(frames)} days", flush=True)

    client.close()


def main() -> int:
    only = sys.argv[1:] or list(SYMBOLS)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, paper_sym in enumerate(only, 1):
        if paper_sym not in SYMBOLS:
            print(f"unknown symbol {paper_sym}", flush=True)
            continue
        instrument, divisor, first_year = SYMBOLS[paper_sym]
        print(
            f"[{i}/{len(only)}] {paper_sym} ({instrument}) from {first_year}  "
            f"elapsed {(time.time() - t0) / 60:.0f}m",
            flush=True,
        )
        pull_instrument(paper_sym, instrument, divisor, first_year)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
