"""Build (or load) the market-intraday-momentum panel inputs once and cache them.

load_mid_panel reads 1.2-1.8M rows per instrument and the box runs at ~1.3GB free, so the build
fails intermittently on a different symbol each time. Nothing about it changes between runs, so
cache the three derived frames and skip it.

Cache: data/_mim_cache/{prices_raw,spreads_raw,events}.parquet
Rebuild with: python _mim_cache.py --rebuild
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

import data_hygiene as dh

warnings.filterwarnings("ignore")

CACHE = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data\_mim_cache")

INDEX = {
    "ES": ("S&P 500", "America/New_York", "XNYS"),
    "NQ": ("Nasdaq 100", "America/New_York", "XNYS"),
    "YM": ("Dow 30", "America/New_York", "XNYS"),
    "ER": ("Russell 2000", "America/New_York", "XNYS"),
    "DA": ("DAX", "Europe/Berlin", "XETR"),
    "CF": ("CAC 40", "Europe/Paris", "XPAR"),
    "FT": ("FTSE 100", "Europe/London", "XLON"),
    "EN": ("Nikkei 225", "Asia/Tokyo", "XTKS"),
    "XP": ("ASX 200", "Australia/Sydney", "XASX"),
}
OFFSETS = {"M_END": 60, "ROD_END": 30, "CLOSE": 0}
STALENESS = 15
RETRIES = 4


def session_closes(cal_code, tz):
    cal = xc.get_calendar(cal_code)
    cl = cal.schedule["close"].dt.tz_convert(tz)
    cmin = cl.dt.hour * 60 + cl.dt.minute
    modal = cmin.groupby(cl.dt.year).transform(lambda s: s.mode().iloc[0])
    reg = cmin == modal
    return pd.Series(cmin[reg].values, index=cl[reg].dt.date)


def events_for(sym, tz, cal_code):
    df = dh.load_mid_panel(sym)[["mid_c", "half_c_bp"]].dropna(subset=["mid_c"])
    loc = df.index.tz_convert(tz)
    df = df.assign(session=loc.date, lmin=loc.hour * 60 + loc.minute)
    closes = session_closes(cal_code, tz)
    df = df[df["session"].isin(closes.index)]
    if df.empty:
        raise ValueError(f"{sym}: no sessions survived the {cal_code} filter")
    df = df.assign(to_close=df["session"].map(closes).values - df["lmin"])
    out = []
    for name, off in OFFSETS.items():
        sub = df[(df.to_close >= off) & (df.to_close < off + STALENESS)]
        if sub.empty:
            raise ValueError(f"{sym}: no prints within {STALENESS}min of {name}")
        last = sub.groupby("session").tail(1)
        out.append(pd.DataFrame({
            "utc_time": last.index, "price": last.mid_c.values,
            "half_bp": last.half_c_bp.values, "event": name,
            "session": last.session.values,
        }))
    del df
    return pd.concat(out, ignore_index=True).sort_values("utc_time")


def build():
    import gc
    price_cols, spread_cols, frames = {}, {}, []
    for sym, (_, tz, cal_code) in INDEX.items():
        for attempt in range(RETRIES):
            try:
                ev = events_for(sym, tz, cal_code)
                break
            except (ValueError, OSError) as e:
                if attempt == RETRIES - 1:
                    raise
                print(f"  {sym}: attempt {attempt+1} failed ({e}); retrying", flush=True)
                gc.collect(); time.sleep(3)
        gc.collect()
        price_cols[sym] = ev.set_index("utc_time")["price"]
        spread_cols[sym] = ev.set_index("utc_time")["half_bp"]
        frames.append(ev.assign(sym=sym)[["utc_time", "sym", "event", "session"]])
        print(f"  {sym}: {len(ev):,} events", flush=True)

    events = pd.concat(frames, ignore_index=True).sort_values("utc_time").reset_index(drop=True)
    prices_raw = pd.DataFrame(price_cols).sort_index()
    prices_raw = prices_raw[~prices_raw.index.duplicated()]
    spreads_raw = pd.DataFrame(spread_cols).reindex(prices_raw.index)

    CACHE.mkdir(parents=True, exist_ok=True)
    prices_raw.to_parquet(CACHE / "prices_raw.parquet")
    spreads_raw.to_parquet(CACHE / "spreads_raw.parquet")
    events.to_parquet(CACHE / "events.parquet", index=False)
    return prices_raw, spreads_raw, events


def load(rebuild: bool = False):
    """-> (prices_raw, spreads_raw, events). Builds and caches on first call."""
    f = CACHE / "prices_raw.parquet"
    if rebuild or not f.exists():
        print("building mim cache (this reads ~13M rows; a few minutes)...", flush=True)
        return build()
    return (
        pd.read_parquet(CACHE / "prices_raw.parquet"),
        pd.read_parquet(CACHE / "spreads_raw.parquet"),
        pd.read_parquet(CACHE / "events.parquet"),
    )


def densify(col):
    first, last = col.first_valid_index(), col.last_valid_index()
    if first is None:
        return col
    out = col.copy()
    out.loc[first:last] = out.loc[first:last].ffill()
    return out


if __name__ == "__main__":
    p, s, e = load(rebuild="--rebuild" in sys.argv)
    print(f"prices_raw  {p.shape}   {p.index.min()} -> {p.index.max()}")
    print(f"spreads_raw {s.shape}")
    print(f"events      {e.shape}   {e.event.value_counts().to_dict()}")
    print(f"cached in   {CACHE}")
