"""_bank_world_indices — pin daily OHLC for the world index CFDs FTMO quotes, so Arc A never
re-hits a throttled API mid-run.

Same lesson as _bank_spy_daily.py (#037): a live fetch inside the analysis hung the run twice.
Fetch once, park it in parquet, work off the parquet.

Source: Yahoo chart JSON (keyless). Stooq was first choice and is now behind a JS proof-of-work
challenge as of 2026-08-15.

KNOWN DEFECT, measured not assumed: some cash indices publish a stale OPEN (open == previous
close). Measured 2026-08-15: ^FTSE 68%, ^GSPC 54%, vs ^GDAXI 0.06% and ^N225 0.8%. A stale open
makes the close->open overnight bar mechanically zero, so those symbols are unusable for any
OVERNIGHT test — but perfectly fine close-to-close. The `stale_open` column is banked alongside so
the analysis can gate on it rather than rediscover it.

Output: data/world_indices.parquet  (MultiIndex columns: symbol x [open,high,low,close,volume])
        data/world_indices_meta.parquet
"""
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36"}
CH = ("https://query1.finance.yahoo.com/v8/finance/chart/{s}"
      "?period1=0&period2=9999999999&interval=1d&events=div%2Csplit")

# label -> (yahoo symbol, the central bank whose decisions move it)
SYMS = {
    "GER40":  ("^GDAXI",    "ECB"),
    "EU50":   ("^STOXX50E", "ECB"),
    "FRA40":  ("^FCHI",     "ECB"),
    "ESP35":  ("^IBEX",     "ECB"),
    "JP225":  ("^N225",     "BOJ"),
    "UK100":  ("^FTSE",     "BOE"),    # no BoE calendar -> A2 (pre-FOMC) only
    "HK50":   ("^HSI",      "-"),      # no own-CB test; breadth for the pre-FOMC leg
    "AUS200": ("^AXJO",     "-"),
    "US500":  ("SPY",       "FOMC"),   # the ETF, not ^GSPC: #037 already established ^GSPC's
    "US500X": ("^GSPC",     "FOMC"),   # open is stale. Both banked so the contrast stays visible.
}


def get(url, tries=5, timeout=60):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            last = e
            print(f"    attempt {k + 1} {type(e).__name__}; backing off")
            time.sleep(4 * (k + 1))
    raise last


def yahoo_ohlc(sym):
    j = json.loads(get(CH.format(s=urllib.parse.quote(sym))))
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
    # bars are stamped at the exchange OPEN in UTC; we want the LOCAL calendar date, because the
    # event calendars are all in local dates too.
    df.index = df.index.tz_convert(r["meta"]["exchangeTimezoneName"]).normalize().tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["open", "close"]), r["meta"]["exchangeTimezoneName"]


if __name__ == "__main__":
    frames, meta = {}, []
    for label, (sym, cb) in SYMS.items():
        try:
            df, tz = yahoo_ohlc(sym)
        except Exception as e:
            print(f"ERR {label:7s} {sym:11s} {type(e).__name__}: {e}")
            continue
        stale = float((df.open == df.close.shift()).mean())
        frames[label] = df
        meta.append({"label": label, "symbol": sym, "cb": cb, "tz": tz, "n": len(df),
                     "start": df.index.min(), "end": df.index.max(), "stale_open": stale,
                     "open_usable": stale < 0.05})
        print(f"OK  {label:7s} {sym:11s} {len(df):6,d} rows  {df.index.min().date()} -> "
              f"{df.index.max().date()}  stale_open {stale:6.2%} "
              f"{'' if stale < 0.05 else '  <- OVERNIGHT TESTS INVALID'}")

    px = pd.concat(frames, axis=1).sort_index()
    px.to_parquet("data/world_indices.parquet")
    m = pd.DataFrame(meta).set_index("label")
    m.to_parquet("data/world_indices_meta.parquet")
    print(f"\nsaved data/world_indices.parquet  {px.shape}")
    print(f"      data/world_indices_meta.parquet")
    print(m[["symbol", "cb", "tz", "n", "stale_open", "open_usable"]].to_string())
