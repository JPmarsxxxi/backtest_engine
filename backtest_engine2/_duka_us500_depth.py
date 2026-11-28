"""Probe how far back Dukascopy's USA500IDXUSD BID/ASK 1-min feed actually goes.

Why: FTMO's MT5 only retains US500.cash ticks to ~2022-08 (broker retention policy, not a data limit).
#037 needs a real, time-varying spread at 18:05 and 09:30 NY across as much of the sample as possible.
Dukascopy publishes free BID and ASK candles separately, so ask-minus-bid IS a measured spread.

Known from #029f/g: Dukascopy spreads run 3-7x WIDER than FTMO's on FX. So Dukascopy gives the SHAPE
(does the spread widen on FOMC eves? by what ratio?) over long history; FTMO ticks give the LEVEL.

Month in the URL is 0-indexed. Records are 24-byte big-endian: (sec, o, c, l, h, vol), prices x1000.
"""
import lzma
import struct
import time

import httpx
import pandas as pd

H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
URL = "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"


def fetch(client, y, m, d, side, tries=5):
    """One day of 1-min candles. Returns DataFrame, 'empty', or an error string."""
    for a in range(tries):
        try:
            r = client.get(URL.format(y=y, m=m, d=d, side=side), headers=H, timeout=90)
        except Exception as e:
            time.sleep(6 * (a + 1))
            continue
        if r.status_code == 200:
            if len(r.content) == 0:
                return "empty"
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
            df = pd.DataFrame(recs, columns=["sec", "o", "c", "l", "h", "v"])
            for col in ("o", "c", "l", "h"):
                df[col] /= 1000.0
            df["ts"] = pd.Timestamp(f"{y}-{m + 1:02d}-{d:02d}", tz="UTC") + pd.to_timedelta(df.sec, unit="s")
            return df
        if r.status_code == 404:
            return "404"
        time.sleep(6 * (a + 1))
    return f"HTTP {r.status_code}"


if __name__ == "__main__":
    # mid-month Wednesdays, walking back to find the first year with data
    PROBES = [(2024, 5, 19), (2021, 5, 16), (2018, 5, 13), (2015, 5, 17),
              (2012, 5, 13), (2010, 5, 16), (2008, 5, 18)]
    with httpx.Client(follow_redirects=True) as client:
        print(f"{'date':<12} {'bid bars':>9} {'ask bars':>9} {'mid':>9} {'half-spread bp':>16}")
        for y, m, d in PROBES:
            b = fetch(client, y, m, d, "BID")
            time.sleep(2)
            a = fetch(client, y, m, d, "ASK")
            time.sleep(2)
            tag = f"{y}-{m + 1:02d}-{d:02d}"
            if not isinstance(b, pd.DataFrame) or not isinstance(a, pd.DataFrame):
                print(f"{tag:<12} {str(b):>9} {str(a):>9}")
                continue
            j = pd.merge(b[["ts", "c"]], a[["ts", "c"]], on="ts", suffixes=("_b", "_a"))
            mid = (j.c_b + j.c_a) / 2
            half = (j.c_a - j.c_b) / mid * 1e4 / 2
            print(f"{tag:<12} {len(b):>9,} {len(a):>9,} {mid.mean():>9.1f} "
                  f"{half.median():>15.2f}  (p75 {half.quantile(.75):.2f})")
