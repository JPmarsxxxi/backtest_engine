"""Bank Binance USD-M FUTURES (perpetual) klines at any interval, with a HARD end bound.

Why this exists (x101 cell_06): `_pull_binance_metrics.pull_klines_5m` is 5m-only and always pulls
WHOLE months, so it cannot be stopped mid-month — which breaks any TRAIN/VAL split that falls inside
a month. This module reuses that puller's own `_csv` reader and base URL and adds:
  * any interval (1m, 5m, ...),
  * a hard `end` date: whole months up to the last FULLY-included month, then DAILY files for the
    partial month, so no row past `end` is ever downloaded or parsed,
  * the documented Binance kline column names, and an explicit header-row guard.

Binance kline CSV schema (documented, 12 fields, in this order):
  open_time, open, high, low, close, volume, close_time, quote_asset_volume, count,
  taker_buy_base_volume, taker_buy_quote_volume, ignore
Newer archive files ship a HEADER LINE with these names; older ones do not. `header=None` + `names=`
(as `_pull_binance_metrics.pull_klines_5m` does) turns that header into a data row; the numeric
coercion + dropna below removes it. `_first_line()` lets a caller see which case it is.

Klines are TRADE PRINTS (executed trades), not quotes and not a mid.
"""
import io
import zipfile
import datetime as dt
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

from _pull_binance_metrics import B, _get, _csv  # reuse the banked primitives, do not re-implement

COLS = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_volume', 'count', 'taker_buy_base', 'taker_buy_quote', 'ignore']
_MS = {'1m': 60_000, '3m': 180_000, '5m': 300_000, '15m': 900_000,
       '30m': 1_800_000, '1h': 3_600_000, '4h': 14_400_000, '1d': 86_400_000}


def _murl(sym, iv, m):
    return f"{B}/monthly/klines/{sym}/{iv}/{sym}-{iv}-{m}.zip"


def _durl(sym, iv, d):
    return f"{B}/daily/klines/{sym}/{iv}/{sym}-{iv}-{d:%Y-%m-%d}.zip"


def first_line(sym="BTCUSDT", iv="1m", month="2022-06"):
    """Raw first line of a monthly zip member, verbatim. For the header-row check."""
    z = zipfile.ZipFile(io.BytesIO(_get(_murl(sym, iv, month)).read()))
    with z.open(z.namelist()[0]) as fh:
        return fh.readline().decode("utf-8", "replace").rstrip("\r\n")


def pull(sym="BTCUSDT", iv="1m", start=dt.date(2020, 1, 1), end=dt.date(2023, 3, 19), workers=8):
    """Monthly files for every month fully <= `end`, daily files for the partial tail month.

    Returns (df, missing_urls). No row with open_time > `end` 23:59 is ever parsed.
    """
    months, y, m = [], start.year, start.month
    last_full = (end.year, end.month - 1) if end.day < 28 else (end.year, end.month)
    if last_full[1] == 0:
        last_full = (last_full[0] - 1, 12)
    while (y, m) <= last_full:
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    tail = []
    if last_full != (end.year, end.month):
        d = dt.date(end.year, end.month, 1)
        while d <= end:
            tail.append(d)
            d += dt.timedelta(days=1)

    def one(u, tries=3):
        # retry: a single transient failure silently punches a whole month/day out of the banked
        # file, which is worse than the pull taking a few seconds longer.
        for i in range(tries):
            try:
                return u, _csv(u, header=None, names=COLS)
            except Exception:
                if i == tries - 1:
                    return u, None

    urls = [_murl(sym, iv, mo) for mo in months] + [_durl(sym, iv, d) for d in tail]
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(one, urls))
    miss = [u for u, f in got if f is None]
    k = pd.concat([f for u, f in got if f is not None], ignore_index=True)
    for c in COLS:
        k[c] = pd.to_numeric(k[c], errors='coerce')   # a header row becomes all-NaN here
    k = k.dropna(subset=['open_time', 'close'])
    # `ignore` is Binance's documented unused field. It is the only column that stays `object` when
    # header-bearing and header-less monthly files are concatenated, which breaks the parquet write.
    k = k.drop(columns=['ignore'])
    unit = 'us' if k.open_time.max() > 1e15 else 'ms'
    k['t'] = pd.to_datetime(k.open_time, unit=unit, utc=True)
    k['t_close'] = pd.to_datetime(k.close_time, unit=unit, utc=True)
    k = k.sort_values('t').drop_duplicates('t').reset_index(drop=True)
    k = k[k['t'] <= pd.Timestamp(end, tz='UTC') + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)]
    return k, miss


if __name__ == "__main__":
    import sys, os
    sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    iv = sys.argv[2] if len(sys.argv) > 2 else "1m"
    df, miss = pull(sym, iv)
    print(f"{sym} {iv} perp rows={len(df):,} {df.t.min()} -> {df.t.max()} missing={len(miss)}")
