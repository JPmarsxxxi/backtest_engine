"""Arc C probe — can we get (a) real EIA Weekly Petroleum Status Report release dates and
(b) intraday WTI with real spreads?

The WPSR is normally Wednesday 10:30 ET but SLIPS TO THURSDAY whenever a federal holiday falls in
the first part of the week. Deriving the schedule from a rule is exactly the kind of thing that
quietly injects wrong dates (cf. the 2003 phantom FOMC meeting in #037), so we want a published
list, not a guess.

Dukascopy WTI symbol candidates are probed too — LIGHTCMDUSD is the usual one.
"""
import lzma
import struct
import urllib.request

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36"}
DUKA = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}


def get(u, hdr=UA, timeout=45, raw=False):
    r = urllib.request.urlopen(urllib.request.Request(u, headers=hdr), timeout=timeout)
    b = r.read()
    return (r.status, b) if raw else (r.status, b.decode("utf-8", "replace"))


print("=== EIA release-date sources ===================================================")
CANDS = [
    ("EIA v2 API ping",  "https://api.eia.gov/v2/petroleum/stoc/wstk/data/?frequency=weekly&data[0]=value&length=5"),
    ("WPSR schedule",    "https://www.eia.gov/petroleum/supply/weekly/schedule.php"),
    ("WPSR archive",     "https://www.eia.gov/petroleum/supply/weekly/archive.php"),
    ("WPSR landing",     "https://www.eia.gov/petroleum/supply/weekly/"),
    ("EIA release cal",  "https://www.eia.gov/calendar/"),
]
for name, u in CANDS:
    try:
        c, b = get(u)
        print(f"{c} {name:18s} {len(b):8,d} B")
        import re
        d = re.findall(r"\b(20\d\d-\d{2}-\d{2}|\d{1,2}/\d{1,2}/20\d\d)\b", b)
        print(f"      date-like tokens: {len(d)}  sample {sorted(set(d))[:6]}")
    except Exception as e:
        print(f"ERR {name:18s} {type(e).__name__}: {str(e)[:70]}")

print("\n=== Dukascopy WTI symbol + coverage ============================================")
# a known EIA Wednesday with data: 2019-06-05
for sym in ["LIGHTCMDUSD", "BRENTCMDUSD", "WTICOUSD", "USOUSD"]:
    url = f"https://datafeed.dukascopy.com/datafeed/{sym}/2019/05/05/BID_candles_min_1.bi5"
    try:
        c, b = get(url, hdr=DUKA, raw=True)
        n = 0
        if b:
            raw = lzma.decompress(b)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(min(n, 3))]
            px = [r[2] / 1000.0 for r in recs]
        else:
            px = []
        print(f"{c} {sym:14s} {len(b):7,d} B  bars {n:5d}  first closes {px}")
    except Exception as e:
        print(f"ERR {sym:14s} {type(e).__name__}: {str(e)[:60]}")
