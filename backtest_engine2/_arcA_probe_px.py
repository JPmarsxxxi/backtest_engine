"""ArcA probe 1 — can we get long daily OHLC for the non-US indices FTMO quotes?

We need OPEN and CLOSE separately (#037's alternating-bar panel is close_T -> open_{T+1}), so a
close-only source is useless here.

Stooq was the first choice and is now behind a JS proof-of-work challenge (checked 2026-08-15:
every symbol, including ones that worked in July, returns the /__verify interstitial). Falling back
to the Yahoo chart JSON endpoint, which is keyless and serves full OHLC.

WATCH: some cash indices publish a stale OPEN (open == previous close), which would make the
overnight bar mechanically zero and the whole arc untestable on that symbol. The `open==prev close`
column below is the check that decides whether a symbol is usable at all.
"""
import json
import time
import urllib.request

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36"}
CH = ("https://query1.finance.yahoo.com/v8/finance/chart/{s}"
      "?period1=0&period2=9999999999&interval=1d&events=div%2Csplit")

CANDS = [
    ("GER40  DAX",     "^GDAXI"),
    ("UK100  FTSE",    "^FTSE"),
    ("EU50   SX5E",    "^STOXX50E"),
    ("JP225  N225",    "^N225"),
    ("US500  SPX",     "^GSPC"),      # control: #037's own market
]


def get(url, tries=4, timeout=60):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            last = e
            print(f"    attempt {k + 1} {type(e).__name__}; retry")
            time.sleep(3 * (k + 1))
    raise last


def yahoo_ohlc(sym):
    j = json.loads(get(CH.format(s=urllib.parse.quote(sym))))
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
    # the daily bar is stamped at the exchange open in UTC; keep the LOCAL calendar date
    tz = r["meta"]["exchangeTimezoneName"]
    df.index = df.index.tz_convert(tz).normalize().tz_localize(None)
    return df[~df.index.duplicated(keep="last")].sort_index()


import urllib.parse  # noqa: E402  (used inside yahoo_ohlc)

for label, sym in CANDS:
    try:
        df = yahoo_ohlc(sym)
        d = df.dropna(subset=["open", "close"])
        on = (d.open.shift(-1) / d.close - 1).dropna() * 1e4
        idy = (d.close / d.open - 1).dropna() * 1e4
        stale = float((d.open == d.close.shift()).mean())
        print(f"OK  {label:14s} {sym:11s} {len(d):6d} rows  "
              f"{d.index.min().date()} -> {d.index.max().date()}")
        print(f"      overnight mean {on.mean():+7.2f} bp  sd {on.std():7.2f}  |  "
              f"intraday mean {idy.mean():+7.2f} bp  sd {idy.std():7.2f}  |  "
              f"open==prev close {stale:6.2%}")
    except Exception as e:
        print(f"ERR {label:14s} {sym:11s} {type(e).__name__}: {e}")
