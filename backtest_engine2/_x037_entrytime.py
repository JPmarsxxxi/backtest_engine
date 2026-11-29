"""Does entering at 18:00 NY (swap-free) instead of 16:00 (cash close) cost any of the edge?

THE QUESTION (#037 Cell 3). The panel enters at SPY's 16:00 close, which sits BEFORE the CFD's
evening break, so the modelled book spans the daily rollover and owes swap: measured -1.75 bp/night
on FTMO US500.cash (swap_mode=1, swap_long=-136.56 pts x 0.01 / 7781). That is 13% of a +13.65 bp
signal. The LIVE book enters 18:00 NY to sit after the break and pay nothing
(overnight_live_v2.py:34, "post-snapshot = swap-free").

So the two representations differ by the 16:00->18:00 segment. Decompose the night:
    16:00 -> 18:00   the piece the live book SKIPS   (and the piece that would owe swap)
    18:00 -> 09:30   the piece the live book ACTUALLY earns
If the skipped piece is ~0, both representations measure the same trade and the swap question
dissolves. If it is large and positive, the backtest overstates what the live book can earn.

DATA: Dukascopy USA500IDXUSD 1-min BID+ASK. Real overnight quoting starts 2018 (verified: 0% of
overnight bars carry ticks in 2015/2016/2017, 87-100% from 2018). So this runs 2018+ only.
Bars with v == 0 are PADDING, not quotes — a stale print repeated. They are rejected, not used.

Control: an equal number of non-event nights, so the comparison is like-for-like on the same feed.
Days are cached to data/duka_us500_days/ so re-runs cost nothing.
"""
import lzma
import struct
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
URL = "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"
NY = "America/New_York"
CACHE = Path("data/duka_us500_days")
START = "2018-01-01"


def _fetch(client, ts, side):
    y, m, d = ts.year, ts.month - 1, ts.day
    for a in range(4):
        try:
            r = client.get(URL.format(y=y, m=m, d=d, side=side), headers=H, timeout=90)
        except Exception:
            time.sleep(4 * (a + 1))
            continue
        if r.status_code == 200:
            if not r.content:
                return pd.DataFrame()
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
            df = pd.DataFrame(recs, columns=["sec", "o", "c", "l", "h", "v"])
            df["c"] /= 1000.0
            df.index = pd.DatetimeIndex(
                pd.Timestamp(ts.date(), tz="UTC") + pd.to_timedelta(df.sec, unit="s")).tz_convert(NY)
            return df[["c", "v"]]
        time.sleep(4 * (a + 1))
    return None


def get_day(client, ts):
    """BID/ASK 1-min for one calendar day, cached. Returns DataFrame [bid, ask, vb, va] or None."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{ts.date()}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    b = _fetch(client, ts, "BID")
    time.sleep(0.7)
    a = _fetch(client, ts, "ASK")
    time.sleep(0.7)
    if b is None or a is None or not len(b) or not len(a):
        return None
    j = pd.DataFrame({"bid": b.c, "ask": a.c, "vb": b.v, "va": a.v}).dropna()
    j.to_parquet(f)
    return j


def quote_at(dfday, day, hh, mm, max_stale_min=15):
    """Last REAL (tick-bearing) quote at or before hh:mm NY on `day`.

    `day` must be passed explicitly: Dukascopy files are per UTC day, so after tz_convert to NY the
    first bar lands on the PREVIOUS NY date (00:00 UTC = 19:00/20:00 NY the day before). Anchoring on
    dfday.index[0].normalize() therefore looks up the wrong date and silently returns nothing.
    """
    if dfday is None or not len(dfday):
        return None
    t1 = pd.Timestamp(pd.Timestamp(day).date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm)
    w = dfday[(dfday.index <= t1) & (dfday.index >= t1 - pd.Timedelta(minutes=max_stale_min))]
    w = w[w.vb > 0]
    if not len(w):
        return None
    r = w.iloc[-1]
    return {"mid": (r.bid + r.ask) / 2, "half_bp": (r.ask - r.bid) / ((r.ask + r.bid) / 2) * 1e4 / 2}


if __name__ == "__main__":
    cal = pd.read_parquet("data/macro_event_calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    fomc = set(cal.loc[cal.event == "FOMC", "date"])

    px = pd.read_parquet("data/spy_daily.parquet")
    px = px[(px.index >= START) & (px.index < "2026-08-14")]
    idx = px.index
    nxt = pd.Series(idx, index=idx).shift(-1)
    eve_mask = nxt.isin(fomc).values & nxt.notna().values

    eves = list(idx[eve_mask])
    rng = np.random.default_rng(37)
    pool = [d for d in idx[~eve_mask][:-1]]
    ctrl = sorted(rng.choice(len(pool), size=min(len(eves), len(pool)), replace=False))
    ctrl = [pool[i] for i in ctrl]

    print(f"FOMC eves {len(eves)}   control nights {len(ctrl)}   ({START}+)")
    rows = []
    with httpx.Client(follow_redirects=True) as client:
        for tag, nights in (("eve", eves), ("ctrl", ctrl)):
            for k, t in enumerate(nights):
                nx = idx[idx.get_loc(t) + 1]
                d0, d1 = get_day(client, t), get_day(client, nx)
                q16, q18 = quote_at(d0, t, 16, 0), quote_at(d0, t, 18, 5)
                q930 = quote_at(d1, nx, 9, 30)
                if not (q16 and q18 and q930):
                    continue
                rows.append({
                    "date": t, "kind": tag,
                    "seg_16_18": (q18["mid"] / q16["mid"] - 1) * 1e4,
                    "seg_18_930": (q930["mid"] / q18["mid"] - 1) * 1e4,
                    "full_16_930": (q930["mid"] / q16["mid"] - 1) * 1e4,
                    "half_18": q18["half_bp"], "half_930": q930["half_bp"],
                })
                if (k + 1) % 20 == 0:
                    print(f"  {tag} {k + 1}/{len(nights)}", flush=True)

    r = pd.DataFrame(rows)
    if not len(r):
        raise SystemExit("no usable nights — check quote_at date anchoring / cache")
    r.to_parquet("data/x037_entrytime.parquet")
    print(f"\nusable nights: {len(r)}  (eve {int((r.kind == 'eve').sum())}, "
          f"ctrl {int((r.kind == 'ctrl').sum())})")
    print(f"\n{'cohort':<8} {'n':>4} {'16:00->18:05':>14} {'18:05->09:30':>14} {'16:00->09:30':>14}")
    for tag in ("eve", "ctrl"):
        x = r[r.kind == tag]
        if not len(x):
            continue
        print(f"{tag:<8} {len(x):>4} {x.seg_16_18.mean():>13.2f}  {x.seg_18_930.mean():>13.2f}  "
              f"{x.full_16_930.mean():>13.2f}")
    e, c = r[r.kind == "eve"], r[r.kind == "ctrl"]
    if len(e) and len(c):
        print(f"\nEVE MINUS CONTROL   16:00->18:05 {e.seg_16_18.mean() - c.seg_16_18.mean():+.2f} bp"
              f"   |   18:05->09:30 {e.seg_18_930.mean() - c.seg_18_930.mean():+.2f} bp")
        print(f"measured half-spread on eves: 18:05 {e.half_18.median():.2f} bp, "
              f"09:30 {e.half_930.median():.2f} bp  -> round trip {e.half_18.median() + e.half_930.median():.2f} bp")
        print("\nREAD: if 16:00->18:05 carries ~none of the eve premium, the live 18:05 entry forfeits")
        print("      nothing and the book is genuinely swap-free. If it carries a lot, the backtest")
        print("      overstates what the live book can earn.")
