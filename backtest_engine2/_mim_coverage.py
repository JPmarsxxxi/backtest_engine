"""Probe true earliest-available year per Dukascopy instrument, at low concurrency.

Distinguishes 404 (genuinely absent) from timeout/error (transient), so a rate-limited
request is never mistaken for missing history. Run alone - do not run alongside a pull.
"""
import lzma
import struct
import time

import httpx
import pandas as pd

BASE = "https://datafeed.dukascopy.com/datafeed"

SYMBOLS = {
    "ES": "USA500IDXUSD", "NQ": "USATECHIDXUSD", "YM": "USA30IDXUSD",
    "ER": "USSC2000IDXUSD", "DA": "DEUIDXEUR", "XX": "EUSIDXEUR",
    "CF": "FRAIDXEUR", "FT": "GBRIDXGBP", "EN": "JPNIDXJPY",
    "XP": "AUSIDXAUD", "IB": "ESPIDXEUR", "SW": "CHEIDXCHF",
    "EO": "NLDIDXEUR", "II": "ITAIDXEUR",
    "GC": "XAUUSD", "SV": "XAGUSD", "PA": "XPDCMDUSD", "PL": "XPTCMDUSD",
    "HG": "COPPERCMDUSD", "CL": "LIGHTCMDUSD", "NG": "GASCMDUSD",
    "AD": "AUDUSD", "BP": "GBPUSD", "CD": "USDCAD", "EC": "EURUSD",
    "JY": "USDJPY", "ME": "USDMXN", "NZ": "NZDUSD", "SF": "USDCHF",
}

client = httpx.Client(timeout=45, limits=httpx.Limits(max_connections=2))


def day_status(instrument: str, day: pd.Timestamp) -> str:
    """-> 'data' | 'empty' | '404' | 'fail'.  404 is authoritative; fail is not."""
    url = (
        f"{BASE}/{instrument}/{day.year}/{day.month - 1:02d}/{day.day:02d}"
        f"/BID_candles_min_1.bi5"
    )
    for attempt in range(5):
        try:
            r = client.get(url)
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return "404"
        if r.status_code != 200:
            time.sleep(2 * (attempt + 1))
            continue
        if not r.content:
            return "empty"
        try:
            raw = lzma.decompress(r.content)
        except lzma.LZMAError:
            return "empty"
        return "data" if len(raw) // 24 > 0 else "empty"
    return "fail"


def year_has_data(instrument: str, year: int) -> str:
    """-> 'data' | 'absent' | 'uncertain' for a year, from 4 sample weekdays."""
    saw_fail = False
    for month, dom in ((3, 12), (6, 11), (9, 10), (11, 13)):
        d = pd.Timestamp(year=year, month=month, day=dom)
        while d.weekday() >= 5:
            d += pd.Timedelta(days=1)
        s = day_status(instrument, d)
        if s == "data":
            return "data"
        if s == "fail":
            saw_fail = True
        time.sleep(0.15)
    return "uncertain" if saw_fail else "absent"


def main() -> None:
    print(f"{'sym':<5}{'instrument':<18}{'first_year':<12}note")
    print("-" * 56)
    for sym, inst in SYMBOLS.items():
        first, note = None, ""
        for year in range(2003, 2019):
            verdict = year_has_data(inst, year)
            if verdict == "data":
                first = year
                break
            if verdict == "uncertain":
                note = f"transient failures at/below {year}"
        print(f"{sym:<5}{inst:<18}{str(first or 'NONE'):<12}{note}", flush=True)


if __name__ == "__main__":
    main()
