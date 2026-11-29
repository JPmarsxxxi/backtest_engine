"""Pull Binance aggTrades HISTORY via the MONTHLY archive, aggregated to 1-min. CHUNKED.

Why monthly: the daily archive only covers recent dates (110 of the first 125 daily requests for
2017-2019 returned 404). History lives in monthly zips reaching back to 2017.

Why chunked AND spooled to disk: a single month can hold 100M+ trades. Two earlier versions died
with ArrayMemoryError - the first loading a month whole (14M rows), the second still holding the
~400MB compressed zip in RAM while decompressing and accumulating every chunk, which grew the
process to 3.9GB on a 16GB box until a 61MiB allocation failed.

Now: the zip is STREAMED TO A TEMP FILE (never held in memory), read from disk in 1M-row chunks,
each reduced to 1-min aggregates immediately, and the running aggregate folded every 10 chunks so
the parts list never grows. A minute can straddle chunks, so the fold re-groups with
sum/max/min/first/last as appropriate. Peak memory is a few hundred MB regardless of month size.

Purpose: the DECAY CHECK #044 has never had. FTMO retains ~1yr of ticks so the venue test is capped
there; the SIGNAL can be checked as far back as the tape goes.
"""
import gc, io, os, sys, tempfile, time, zipfile
from pathlib import Path
import httpx, numpy as np, pandas as pd

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
URL = ("https://data.binance.vision/data/spot/monthly/aggTrades/"
       "{s}/{s}-aggTrades-{m}.zip")
COLS = ["a", "p", "q", "f", "l", "T", "m", "M"]
CHUNK = 1_000_000
FOLD = 10


def reduce_chunk(df):
    df["p"] = df.p.astype("float64"); df["q"] = df.q.astype("float64")
    df["m"] = df.m.astype(bool)
    tmax = float(np.nanmax(df["T"].values))
    unit = "ms" if tmax < 1e14 else ("us" if tmax < 1e17 else "ns")
    key = pd.to_datetime(df["T"], unit=unit, utc=True).dt.floor("1min")
    df["quote"] = df.p * df.q
    df["bq"] = np.where(~df.m, df.q, 0.0)
    df["sq"] = np.where(df.m, df.q, 0.0)
    df["bn"] = (~df.m).astype("int32")
    df["sn"] = df.m.astype("int32")
    return df.groupby(key).agg(
        open=("p", "first"), high=("p", "max"), low=("p", "min"), close=("p", "last"),
        vol=("q", "sum"), quote=("quote", "sum"), n=("p", "size"),
        buy_vol=("bq", "sum"), sell_vol=("sq", "sum"),
        n_buy=("bn", "sum"), n_sell=("sn", "sum"))


def combine(parts):
    a = pd.concat(parts)
    return a.groupby(level=0).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), vol=("vol", "sum"), quote=("quote", "sum"), n=("n", "sum"),
        buy_vol=("buy_vol", "sum"), sell_vol=("sell_vol", "sum"),
        n_buy=("n_buy", "sum"), n_sell=("n_sell", "sum"))


def main():
    sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    cache = DATA / f"binance_{sym.lower()}_monthly"
    cache.mkdir(parents=True, exist_ok=True)
    months = pd.period_range("2017-08", pd.Timestamp.utcnow().to_period("M") - 1, freq="M")
    todo = [m for m in months if not (cache / f"{m}.parquet").exists()]
    print(f"{sym}: {len(months)} months, cached {len(months)-len(todo)}, to pull {len(todo)}",
          flush=True)
    t0, ok, miss = time.time(), 0, 0
    with httpx.Client(timeout=900) as cl:
        for i, m in enumerate(todo, 1):
            tmp = os.path.join(tempfile.gettempdir(), f"_bz_{sym}_{m}.zip")
            okdl = False
            for a in range(4):
                try:
                    with cl.stream("GET", URL.format(s=sym, m=str(m)),
                                   follow_redirects=True) as r:
                        if r.status_code == 404:
                            break
                        if r.status_code != 200:
                            time.sleep(min(2 ** a, 20)); continue
                        with open(tmp, "wb") as fh:          # never in RAM
                            for blk in r.iter_bytes(1 << 20):
                                fh.write(blk)
                    okdl = True; break
                except Exception:
                    time.sleep(min(2 ** a, 20)); continue
            if not okdl:
                miss += 1
                pd.DataFrame().to_parquet(cache / f"{m}.parquet")
                if os.path.exists(tmp): os.remove(tmp)
                continue
            with zipfile.ZipFile(tmp) as z:
                nm = z.namelist()[0]
                with z.open(nm) as fh:
                    hdr = b"agg_trade_id" in fh.read(64)
                acc, parts = None, []
                with z.open(nm) as fh:
                    for ch in pd.read_csv(fh, header=0 if hdr else None,
                                          names=None if hdr else COLS, chunksize=CHUNK):
                        if hdr:
                            ch.columns = COLS[:len(ch.columns)]
                        parts.append(reduce_chunk(ch))
                        del ch
                        if len(parts) >= FOLD:               # fold so parts never grows
                            parts = [combine(([acc] if acc is not None else []) + parts)]
                            acc, parts = parts[0], []
                            gc.collect()
                res = combine(([acc] if acc is not None else []) + parts) if (acc is not None or parts) else None
            os.remove(tmp)
            if res is None or not len(res):
                miss += 1; pd.DataFrame().to_parquet(cache / f"{m}.parquet"); continue
            res.to_parquet(cache / f"{m}.parquet")
            del res, acc, parts
            gc.collect()
            ok += 1
            el = time.time() - t0
            print(f"  {i}/{len(todo)} {m}  ok {ok} miss {miss}  {el/i:.0f}s/mo  "
                  f"eta {(len(todo)-i)*el/i/60:.0f}m", flush=True)
    print(f"DONE {sym}: ok {ok} miss {miss} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
