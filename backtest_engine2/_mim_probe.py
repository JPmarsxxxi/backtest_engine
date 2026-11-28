"""Probe Dukascopy symbols for the market-intraday-momentum universe.

One BID + one ASK request per symbol on a known-good weekday. Confirms the symbol
exists and returns parseable bi5 before committing to a multi-hour full pull.
"""
import lzma
import struct
import sys

import httpx
import pandas as pd

BASE = "https://datafeed.dukascopy.com/datafeed"
PROBE_DAY = pd.Timestamp("2019-06-12")  # a Wednesday

# paper symbol -> dukascopy instrument
SYMBOLS = {
    # equity index (14 of the paper's 17)
    "ES": "USA500IDXUSD",
    "NQ": "USATECHIDXUSD",
    "YM": "USA30IDXUSD",
    "ER": "USSC2000IDXUSD",
    "DA": "DEUIDXEUR",
    "XX": "EUSIDXEUR",
    "CF": "FRAIDXEUR",
    "FT": "GBRIDXGBP",
    "EN": "JPNIDXJPY",
    "XP": "AUSIDXAUD",
    "IB": "ESPIDXEUR",
    "SW": "CHEIDXCHF",
    "EO": "NLDIDXEUR",
    "II": "ITAIDXEUR",
    # commodity (7 of the paper's 21)
    "GC": "XAUUSD",
    "SV": "XAGUSD",
    "PA": "XPDUSD",
    "PL": "XPTUSD",
    "HG": "COPPERCMDUSD",
    "CL": "LIGHTCMDUSD",
    "NG": "GASCMDUSD",
    # currency (8 of 8; 7 already on disk, MXN is the gap)
    "AD": "AUDUSD",
    "BP": "GBPUSD",
    "CD": "USDCAD",
    "EC": "EURUSD",
    "JY": "USDJPY",
    "ME": "USDMXN",
    "NZ": "NZDUSD",
    "SF": "USDCHF",
}


def probe(client, instrument, side, day):
    url = (
        f"{BASE}/{instrument}/{day.year}/{day.month - 1:02d}/{day.day:02d}"
        f"/{side}_candles_min_1.bi5"
    )
    try:
        r = client.get(url)
    except Exception as e:
        return f"ERR {type(e).__name__}"
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    if len(r.content) == 0:
        return "EMPTY"
    try:
        raw = lzma.decompress(r.content)
    except lzma.LZMAError:
        return "BAD_LZMA"
    n = len(raw) // 24
    if n == 0:
        return "0_RECS"
    recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
    df = pd.DataFrame(recs, columns=["sec", "open", "close", "low", "high", "vol"])
    live = int((df["vol"] > 0).sum())
    return f"OK {n} recs, {live} live"


def main():
    client = httpx.Client(timeout=30)
    print(f"probe day: {PROBE_DAY.date()}  ({len(SYMBOLS)} symbols, bid+ask)\n")
    print(f"{'paper':<6} {'dukascopy':<18} {'BID':<22} {'ASK':<22}")
    print("-" * 70)
    bad = []
    for paper_sym, instrument in SYMBOLS.items():
        b = probe(client, instrument, "BID", PROBE_DAY)
        a = probe(client, instrument, "ASK", PROBE_DAY)
        print(f"{paper_sym:<6} {instrument:<18} {b:<22} {a:<22}")
        if not (b.startswith("OK") and a.startswith("OK")):
            bad.append((paper_sym, instrument, b, a))
    print("-" * 70)
    if bad:
        print(f"\n{len(bad)} symbol(s) need attention:")
        for p, i, b, a in bad:
            print(f"  {p} ({i}): bid={b} ask={a}")
    else:
        print("\nall symbols resolved with both sides.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
