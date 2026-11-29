"""Arc C — pull Dukascopy WTI (LIGHTCMDUSD) 1-min BID+ASK around EIA release days.

Days pulled:
  * every WPSR release day 2013-2026 (731)                       BID + ASK
  * every Tuesday and Friday in the same span, as CONTROLS       BID + ASK
Thursday is deliberately NOT used as a control: the EIA natural-gas storage report also lands at
10:30 ET on Thursdays, so a "quiet day" control built from Thursdays would be contaminated by a
different scheduled announcement.

Raw days are cached to data/duka_wti_days/ so every later question is free. Coverage measured
2026-08-15: 92-96% live bars every year 2013-2026, so unlike #037's US500 there is no
early-years hole to work around.

Bars with v == 0 are PADDING (a stale print repeated), not quotes. They are kept in the cache but
must be filtered at use time — the cache is raw, the analysis is opinionated.
"""
import lzma
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local

import httpx
import pandas as pd

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
CACHE = DATA / "duka_wti_days"
SYM = "LIGHTCMDUSD"
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
URL = "https://datafeed.dukascopy.com/datafeed/" + SYM + "/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"
NY = "America/New_York"
DIV = 1000.0


def _fetch(client, ts, side):
    y, m, d = ts.year, ts.month - 1, ts.day          # month is 0-INDEXED in the URL
    for a in range(5):
        try:
            r = client.get(URL.format(y=y, m=m, d=d, side=side), headers=H, timeout=90)
        except Exception:
            time.sleep(3 * (a + 1))
            continue
        if r.status_code == 200:
            if not r.content:
                return pd.DataFrame()
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
            df = pd.DataFrame(recs, columns=["sec", "o", "c", "l", "h", "v"])
            df["c"] /= DIV
            df.index = pd.DatetimeIndex(
                pd.Timestamp(ts.date(), tz="UTC") + pd.to_timedelta(df.sec, unit="s")).tz_convert(NY)
            return df[["c", "v"]]
        if r.status_code == 404:
            return pd.DataFrame()
        time.sleep(3 * (a + 1))
    return None


def get_day(client, ts):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{pd.Timestamp(ts).date()}.parquet"
    if f.exists():
        return "cached"
    b = _fetch(client, ts, "BID")
    a = _fetch(client, ts, "ASK")
    if b is None or a is None:
        return "fail"
    if not len(b) or not len(a):
        pd.DataFrame(columns=["bid", "ask", "vb", "va"]).to_parquet(f)
        return "empty"
    pd.DataFrame({"bid": b.c, "ask": a.c, "vb": b.v, "va": a.v}).dropna().to_parquet(f)
    return "ok"


if __name__ == "__main__":
    cal = pd.read_parquet(DATA / "eia_wpsr_calendar.parquet")
    rel = pd.DatetimeIndex(cal.release)
    rel = rel[rel <= pd.Timestamp.now()]
    ctl = pd.date_range("2013-01-01", pd.Timestamp.now(), freq="D")
    ctl = ctl[ctl.dayofweek.isin([1, 4])]                       # Tuesday, Friday
    days = pd.DatetimeIndex(sorted(set(rel) | set(ctl)))
    todo = [d for d in days if not (CACHE / f"{d.date()}.parquet").exists()]
    print(f"days total {len(days)}  already cached {len(days) - len(todo)}  to pull {len(todo)}", flush=True)

    # SERIAL was ~4 s/day => 3 h for the full set, so this runs 6 workers.
    #
    # THE THING THAT ACTUALLY MATTERED: measured 2026-08-15, the FIRST request on a fresh
    # httpx.Client costs ~14 s (connection setup) and every subsequent request on that same client
    # costs ~0.2 s. A first attempt opened a new Client per DAY and was therefore SLOWER than the
    # serial version — ~18 s/day. So each worker THREAD keeps ONE client for its whole life
    # (thread-local, because httpx.Client is not documented as safe to share across threads).
    # Concurrency was never the bottleneck; connection reuse was.
    n, lk, tl = {"ok": 0, "empty": 0, "fail": 0}, Lock(), local()

    def work(d):
        if not hasattr(tl, "cl"):
            tl.cl = httpx.Client()
        r = get_day(tl.cl, d)
        with lk:
            n[r if r != "cached" else "ok"] += 1
            t = sum(n.values())
            if t % 100 == 0:
                print(f"  {t}/{len(todo)}  {n}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(work, todo))
    print(f"DONE {n}", flush=True)
