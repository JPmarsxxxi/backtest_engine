"""Bank SPY daily OHLCV to parquet so #037's notebook does not depend on a live Yahoo call.

Why: overnight_rf_features.yahoo_ohlc hits query1.finance.yahoo.com with no cache and no retry
(overnight_rf_features.py:16-24). Yahoo throttles after repeated pulls, and a notebook whose numbers
come off a live fetch is not reproducible — two runs a month apart silently measure different samples.
Fetch once, pin it, re-run this script deliberately when the sample should be extended.

Output: data/spy_daily.parquet  [open, high, low, close, volume], DatetimeIndex (normalized, tz-naive)
"""
import sys
import time

import httpx
import pandas as pd

URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
       "?period1=-631152000&period2=9999999999&interval=1d")
OUT = "data/spy_daily.parquet"


def fetch(sym, tries=5):
    last = None
    for a in range(tries):
        try:
            r = httpx.get(URL.format(sym=sym), headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                q = res["indicators"]["quote"][0]
                df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                                  index=pd.to_datetime(res["timestamp"], unit="s"))
                df.index = df.index.normalize()
                return df.dropna(subset=["open", "close"])
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:60]}"
        print(f"  attempt {a + 1} failed ({last}); backing off", flush=True)
        time.sleep(8 * (a + 1))
    return None


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    df = fetch(sym)
    if df is None:
        print("FAILED — Yahoo unreachable. Existing parquet (if any) left untouched.")
        sys.exit(1)
    df.to_parquet(OUT)
    print(f"saved {OUT}  {len(df):,} rows  {df.index.min().date()} -> {df.index.max().date()}")
    print(df.tail(3).to_string())
