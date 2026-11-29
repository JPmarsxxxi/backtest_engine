"""Pull Dukascopy 1-min BID+ASK candles (with per-side volume) for the EDA instrument set.

Why: the only volume that exists for this programme is Dukascopy's. It was previously pulled only
for specific studies, so coverage is patchy - US500 had 347 scattered days across 13 years and
JP225 had 108. The volume-based ideas (TWAP regularity, absorption) need dense history on the
LOW-SPREAD instruments, and FX carries volume too, so EURUSD/GBPUSD/USDJPY are included.

Reuses _arcC_pull.py's decoder and its hard-won lesson: keep ONE httpx.Client per worker THREAD
(thread-local). The first request on a fresh client costs ~14s, every later one ~0.2s - connection
reuse, not concurrency, is what makes this finish.

Resumable: a day already cached is skipped, so re-running continues where it stopped.
Bars with v == 0 are PADDING (a stale print repeated). Kept raw in the cache, filter at use time.
"""
import lzma
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local

import httpx
import pandas as pd

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
NY = "America/New_York"

# symbol -> (dukascopy code, price divisor, cache dir)
SYMS = {
    "US500":  ("USA500IDXUSD", 1000.0, "duka_us500_days"),
    "JP225":  ("JPNIDXJPY",    1000.0, "duka_jp225_days"),
    "EURUSD": ("EURUSD",       100000.0, "duka_eurusd_days"),
    "GBPUSD": ("GBPUSD",       100000.0, "duka_gbpusd_days"),
    "USDJPY": ("USDJPY",       1000.0,   "duka_usdjpy_days"),
}
START = "2019-01-01"


def _fetch(client, code, div, ts, side):
    url = (f"https://datafeed.dukascopy.com/datafeed/{code}/"
           f"{ts.year}/{ts.month - 1:02d}/{ts.day:02d}/{side}_candles_min_1.bi5")
    # Dukascopy rate-limits: connection resets and timeouts are COMMON and transient, not fatal.
    # Measured 2026-08-19: the same URL that ConnectTimeout'd returned 200 on a later attempt.
    for a in range(8):
        try:
            r = client.get(url, headers=H, timeout=90)
        except Exception:
            time.sleep(min(2 ** a, 30))
            continue
        if r.status_code == 200:
            if not r.content:
                return pd.DataFrame()
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
            df = pd.DataFrame(recs, columns=["sec", "o", "c", "l", "h", "v"])
            df["c"] /= div
            df.index = pd.DatetimeIndex(
                pd.Timestamp(ts.date(), tz="UTC") + pd.to_timedelta(df.sec, unit="s")
            ).tz_convert(NY)
            return df[["c", "v"]]
        if r.status_code == 404:
            return pd.DataFrame()
        time.sleep(2 * (a + 1))
    return None


def main():
    only = sys.argv[1:] or list(SYMS)
    days = pd.date_range(START, pd.Timestamp.now().normalize(), freq="D")
    days = days[days.dayofweek < 5]                     # weekdays only

    for name in only:
        code, div, sub = SYMS[name]
        cache = DATA / sub
        cache.mkdir(parents=True, exist_ok=True)
        todo = [d for d in days if not (cache / f"{d.date()}.parquet").exists()]
        print(f"\n=== {name} ({code}) -> {sub}", flush=True)
        print(f"    weekdays {len(days)}  cached {len(days)-len(todo)}  to pull {len(todo)}",
              flush=True)
        if not todo:
            continue

        n, lk, tl = {"ok": 0, "empty": 0, "fail": 0}, Lock(), local()
        t0 = time.time()

        def work(ts):
            if not hasattr(tl, "cl"):
                tl.cl = httpx.Client(http2=False)
            f = cache / f"{ts.date()}.parquet"
            if f.exists():
                return
            b = _fetch(tl.cl, code, div, ts, "BID")
            a = _fetch(tl.cl, code, div, ts, "ASK")
            if b is None or a is None:
                k = "fail"
            elif not len(b) or not len(a):
                pd.DataFrame(columns=["bid", "ask", "vb", "va"]).to_parquet(f)
                k = "empty"
            else:
                pd.DataFrame({"bid": b.c, "ask": a.c, "vb": b.v, "va": a.v}
                             ).dropna().to_parquet(f)
                k = "ok"
            with lk:
                n[k] += 1
                done = sum(n.values())
                if done % 200 == 0:
                    el = time.time() - t0
                    print(f"    {done}/{len(todo)}  ok {n['ok']} empty {n['empty']} "
                          f"fail {n['fail']}  {el/done:.2f}s/day  eta {(len(todo)-done)*el/done/60:.0f}m",
                          flush=True)

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(work, todo))
        print(f"    DONE {name}: ok {n['ok']}  empty {n['empty']}  fail {n['fail']}  "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
