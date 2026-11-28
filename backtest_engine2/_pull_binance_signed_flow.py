"""Pull GENUINE signed order flow (Binance aggTrades) and aggregate to 1-min.

Why this exists: no feed this programme owns carries signed trade flow.
  - FTMO/MT5 is quote-only: volume, last and BUY/SELL flags are all 0% (verified 2026-08-19).
  - Dukascopy vb/va are the BID-feed and ASK-feed volumes, NOT buyer/seller classification -
    their imbalance has -0.017 contemporaneous correlation with the same-bar return, i.e. no
    directional content at all.

Binance aggTrades carries `m` = isBuyerMaker: m==True means the BUYER was the maker, so the
AGGRESSOR was a seller. That is a real trade classification, free, no key.

Crypto is not an FTMO-shaped venue, so this is for MECHANISM TESTING: does an order-splitting
footprint exist and is it detectable at all? Only if yes is it worth hunting a proxy on the
instruments we can actually trade.

Aggregates each day to 1-min so the archive stays small (raw is ~7.4 MB/day compressed per symbol).
Resumable: a day already saved is skipped.
"""
import io
import sys
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
SYMS = ["BTCUSDT", "ETHUSDT"]
DAYS = 3400          # back to ~2017 for the decay check (FTMO only retains ~1yr)
URL = ("https://data.binance.vision/data/spot/daily/aggTrades/"
       "{s}/{s}-aggTrades-{d}.zip")
COLS = ["a", "p", "q", "f", "l", "T", "m", "M"]


def fetch_day(client, sym, day):
    for a in range(5):
        try:
            r = client.get(URL.format(s=sym, d=day), timeout=120, follow_redirects=True)
        except Exception:
            time.sleep(min(2 ** a, 20))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            with z.open(z.namelist()[0]) as fh:
                head = fh.read(64)
            has_header = b"agg_trade_id" in head or b"aggTradeId" in head
            with z.open(z.namelist()[0]) as fh:
                df = pd.read_csv(fh, header=0 if has_header else None,
                                 names=None if has_header else COLS)
            if has_header:
                df.columns = COLS[:len(df.columns)]
            return df
        time.sleep(min(2 ** a, 20))
    return None


def to_minute(df):
    """1-min bars with TRUE signed flow. m==True -> buyer was maker -> seller was the aggressor."""
    df = df.copy()
    df["p"] = df.p.astype(float)
    df["q"] = df.q.astype(float)
    df["m"] = df.m.astype(bool)
    # Binance changed the aggTrades dump timestamp unit partway through the archive: older files
    # are milliseconds, newer ones microseconds. Detect from magnitude instead of assuming - a
    # hardcoded "ms" silently yields year-58595 timestamps on the newer files.
    tmax = float(np.nanmax(df["T"].values))
    unit = "ms" if tmax < 1e14 else ("us" if tmax < 1e17 else "ns")
    df["ts"] = pd.to_datetime(df["T"], unit=unit, utc=True)
    df["quote"] = df.p * df.q
    buy = ~df.m                                     # aggressor = BUYER
    g = df.groupby(df.ts.dt.floor("1min"))
    out = pd.DataFrame({
        "open":   g.p.first(),
        "high":   g.p.max(),
        "low":    g.p.min(),
        "close":  g.p.last(),
        "vol":    g.q.sum(),
        "quote":  g.quote.sum(),
        "n":      g.size(),
        "buy_vol":  df[buy].groupby(df.ts[buy].dt.floor("1min")).q.sum(),
        "sell_vol": df[~buy].groupby(df.ts[~buy].dt.floor("1min")).q.sum(),
        "n_buy":    df[buy].groupby(df.ts[buy].dt.floor("1min")).size(),
        "n_sell":   df[~buy].groupby(df.ts[~buy].dt.floor("1min")).size(),
    })
    return out.fillna({"buy_vol": 0, "sell_vol": 0, "n_buy": 0, "n_sell": 0})


def main():
    syms = sys.argv[1:] or SYMS
    end = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
    days = pd.date_range(end - pd.Timedelta(days=DAYS - 1), end, freq="D")

    with httpx.Client() as cl:
        for sym in syms:
            cache = DATA / f"binance_{sym.lower()}_1m"
            cache.mkdir(parents=True, exist_ok=True)
            todo = [d for d in days if not (cache / f"{d.date()}.parquet").exists()]
            print(f"\n=== {sym}: {len(days)} days, cached {len(days)-len(todo)}, "
                  f"to pull {len(todo)}", flush=True)
            t0, ok, miss = time.time(), 0, 0
            for i, d in enumerate(todo, 1):
                ds = str(d.date())
                raw = fetch_day(cl, sym, ds)
                if raw is None or not len(raw):
                    miss += 1
                    pd.DataFrame().to_parquet(cache / f"{ds}.parquet")
                    continue
                to_minute(raw).to_parquet(cache / f"{ds}.parquet")
                ok += 1
                if i % 25 == 0:
                    el = time.time() - t0
                    print(f"    {i}/{len(todo)}  ok {ok} miss {miss}  {el/i:.1f}s/day  "
                          f"eta {(len(todo)-i)*el/i/60:.0f}m", flush=True)
            print(f"    DONE {sym}: ok {ok} miss {miss} ({(time.time()-t0)/60:.1f} min)",
                  flush=True)


if __name__ == "__main__":
    main()
