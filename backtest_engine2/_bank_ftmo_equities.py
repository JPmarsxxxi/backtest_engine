"""_bank_ftmo_equities — daily OHLC for the 40 US FTMO equities with an EDGAR earnings history,
plus SPY as the market leg.

Split/dividend handling: Yahoo's chart endpoint returns RAW OHLC plus an adjclose series. A raw
close/open across a split date is a fake -50% move, and this study measures single-day returns
around a scheduled event, so an unhandled split would land as a giant outlier. We therefore take
the split ratio series and build an adjustment factor explicitly rather than trusting adjclose
(which also folds in dividends, and dividends belong in the overnight gap for real).

Output: data/ftmo_equities.parquet  (MultiIndex columns: ticker x [open,high,low,close,volume])
"""
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36"}
CH = ("https://query1.finance.yahoo.com/v8/finance/chart/{s}"
      "?period1=0&period2=9999999999&interval=1d&events=div%2Csplit")


def get(url, tries=5, timeout=60):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
        except Exception as e:
            last = e
            time.sleep(3 * (k + 1))
    raise last


def yahoo(sym):
    j = json.loads(get(CH.format(s=urllib.parse.quote(sym))))
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
    df.index = df.index.tz_convert("America/New_York").normalize().tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index().dropna(subset=["open", "close"])

    # SPLITS: NOTHING TO DO — Yahoo's chart `indicators.quote` OHLC is ALREADY split-adjusted.
    # The first version of this file applied its own cumulative split factor on top and thereby
    # DOUBLE-adjusted, manufacturing fake gaps in 37 of 40 tickers (NVDA "895%"). Verified
    # 2026-08-15: raw NVDA glides through its 2024 10:1 split at ~$120 with no discontinuity, and
    # the worst raw overnight gap across the whole history is 30.6% with none above 35%.
    # `adjclose` is still avoided — it folds in dividends, and the dividend drop is a REAL part of
    # the overnight gap this study measures.
    sp = (r.get("events") or {}).get("splits") or {}
    return df, len(sp)


if __name__ == "__main__":
    cal = pd.read_parquet(f"{DATA}\\earnings_calendar.parquet")
    tick = sorted(cal.ticker.unique())
    frames, meta = {}, []
    for t in tick + ["SPY"]:
        sym = t.replace(".", "-")                   # Yahoo uses BRK-B
        try:
            df, nsp = yahoo(sym)
        except Exception as e:
            print(f"ERR {t:6s} {type(e).__name__}: {e}")
            continue
        frames[t] = df
        # a surviving raw gap beyond +-35% is the tell that a split was missed
        g = (df.open / df.close.shift() - 1).abs()
        meta.append({"ticker": t, "n": len(df), "start": df.index.min(), "end": df.index.max(),
                     "splits": nsp, "max_gap": float(g.max()), "n_gap_gt_35pct": int((g > 0.35).sum())})
        print(f"OK  {t:6s} {len(df):6,d} rows  {df.index.min().date()} -> {df.index.max().date()}"
              f"  splits {nsp}  worst overnight gap {g.max():6.1%}"
              f"{'   <- CHECK' if g.max() > 0.35 else ''}")

    px = pd.concat(frames, axis=1).sort_index()
    px.to_parquet(f"{DATA}\\ftmo_equities.parquet")
    m = pd.DataFrame(meta).set_index("ticker")
    print(f"\nsaved data/ftmo_equities.parquet {px.shape}")
    print(f"  tickers with an unexplained >35% overnight gap: "
          f"{m[m.n_gap_gt_35pct > 0].index.tolist() or 'none'}")
