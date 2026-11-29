"""Arc A — the two gates that decide whether the Tokyo pre-FOMC session is tradable.

GATE 1  REPLICATION. The +24.33 bp signal was measured on the ^N225 CASH index, open 09:00 JST to
        close 15:00 JST. What we could actually trade is a JP225 CFD that quotes CONTINUOUSLY
        through the Tokyo night. The cash index "open" is a print struck once a day; the CFD price
        at 09:00 JST is a live quote that has already absorbed the overnight futures move. If the
        CFD's 09:00->15:00 return does not track the cash open->close return, the signal is an
        artifact of the price series and untradeable. This is the exact failure that killed #016 —
        a backtest that fit a property of the SERIES rather than of the MARKET.

GATE 2  COST. Standing rule ([[spread-cost-playbook]]): edge/trade must be >= 5-10x the round-trip
        spread or the idea dies BEFORE any backtest. Edge is +24.33 bp, so the round trip must come
        in under ~4.9 bp to pass at 5x, under ~2.4 bp to pass at 10x.

DATA: Dukascopy JPNIDXJPY 1-min BID+ASK. Dukascopy quotes measured 3-7x WIDER than real FTMO
spreads on US500 (#029f/g), so whatever this shows is a conservative UPPER bound on FTMO cost —
passing here means passing there, failing here is not yet fatal.

Bars with v == 0 are PADDING (a stale print repeated), not quotes, and are rejected — same rule as
_x037_entrytime.py. Days are cached so re-runs are free.
"""
import lzma
import struct
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
URL = "https://datafeed.dukascopy.com/datafeed/JPNIDXJPY/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"
TK = "Asia/Tokyo"
CACHE = Path("data/duka_jp225_days")
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
DIV = 1000.0        # Dukascopy integer scaling; verified against the cash index below


def _fetch(client, ts, side):
    y, m, d = ts.year, ts.month - 1, ts.day          # month is 0-INDEXED in the URL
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
            df["c"] /= DIV
            df.index = pd.DatetimeIndex(
                pd.Timestamp(ts.date(), tz="UTC") + pd.to_timedelta(df.sec, unit="s")).tz_convert(TK)
            return df[["c", "v"]]
        if r.status_code == 404:
            return pd.DataFrame()
        time.sleep(4 * (a + 1))
    return None


def get_day(client, ts):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{ts.date()}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    b = _fetch(client, ts, "BID")
    time.sleep(0.5)
    a = _fetch(client, ts, "ASK")
    time.sleep(0.5)
    if b is None or a is None:
        return None
    if not len(b) or not len(a):
        out = pd.DataFrame(columns=["bid", "ask", "vb", "va"])
    else:
        out = pd.DataFrame({"bid": b.c, "ask": a.c, "vb": b.v, "va": a.v}).dropna()
    out.to_parquet(f)
    return out


def quote_at(dfday, day, hh, mm, max_stale_min=10):
    """Last real (v>0) quote at or just before hh:mm JST on `day`.

    `day` is passed explicitly rather than inferred from dfday.index[0]: Dukascopy files are per
    UTC day, so the first bar can land on a different LOCAL date. That inference bug cost #037 a
    whole run (it returned 0 usable events).
    """
    if dfday is None or not len(dfday):
        return None
    t1 = pd.Timestamp(pd.Timestamp(day).date(), tz=TK) + pd.Timedelta(hours=hh, minutes=mm)
    w = dfday[(dfday.index <= t1) & (dfday.index >= t1 - pd.Timedelta(minutes=max_stale_min))]
    w = w[(w.vb > 0) & (w.va > 0)]
    if not len(w):
        return None
    r = w.iloc[-1]
    return float(r.bid), float(r.ask)


if __name__ == "__main__":
    mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
    fomc = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))
    fomc = fomc[(fomc >= "2013-01-01") & (fomc <= pd.Timestamp.now())]
    px = pd.read_parquet(f"{DATA}\\world_indices.parquet")["JP225"].dropna(subset=["open", "close"])

    rows = []
    with httpx.Client(http2=False) as cl:
        for i, d in enumerate(fomc):
            day = get_day(cl, d)
            o = quote_at(day, d, 9, 0)          # Tokyo open
            c = quote_at(day, d, 15, 0)         # Tokyo close
            if o is None or c is None:
                rows.append({"date": d, "ok": False})
                continue
            mid_o, mid_c = (o[0] + o[1]) / 2, (c[0] + c[1]) / 2
            cash = px.loc[d] if d in px.index else None
            rows.append({
                "date": d, "ok": True,
                "cfd_bp": (mid_c / mid_o - 1) * 1e4,
                "cash_bp": ((cash.close / cash.open - 1) * 1e4) if cash is not None else np.nan,
                "cfd_open": mid_o, "cash_open": cash.open if cash is not None else np.nan,
                "half_o_bp": (o[1] - o[0]) / 2 / mid_o * 1e4,
                "half_c_bp": (c[1] - c[0]) / 2 / mid_c * 1e4,
            })
            if (i + 1) % 20 == 0:
                print(f"  ...{i + 1}/{len(fomc)}", file=sys.stderr)

    t = pd.DataFrame(rows).set_index("date")
    t.to_parquet(f"{DATA}\\arcA_jp225_costs.parquet")
    g = t[t.ok].dropna(subset=["cfd_bp", "cash_bp"])
    print(f"\nFOMC days attempted {len(t)}   with usable CFD quotes at BOTH 09:00 and 15:00 JST "
          f"{int(t.ok.sum())}   matched to cash {len(g)}")
    if not len(g):
        sys.exit("no usable days — check DIV / symbol / coverage before drawing any conclusion")

    print(f"\nprice level check: CFD open {g.cfd_open.median():,.0f} vs cash open "
          f"{g.cash_open.median():,.0f}  ratio {g.cfd_open.median() / g.cash_open.median():.4f}"
          f"   (a ratio far from 1.0 means DIV={DIV:.0f} is wrong)")

    print("\n" + "=" * 76)
    print("GATE 1  REPLICATION — CFD 09:00->15:00 JST vs cash open->close")
    print("=" * 76)
    print(f"  cash  mean {g.cash_bp.mean():+7.2f} bp   CFD   mean {g.cfd_bp.mean():+7.2f} bp")
    print(f"  correlation {g.cfd_bp.corr(g.cash_bp):+.4f}   "
          f"mean tracking error {(g.cfd_bp - g.cash_bp).abs().mean():.2f} bp")
    t_cfd = g.cfd_bp.mean() / (g.cfd_bp.std(ddof=1) / np.sqrt(len(g)))
    print(f"  CFD event t {t_cfd:+.2f}   hit {float((g.cfd_bp > 0).mean()):.1%}")

    print("\n" + "=" * 76)
    print("GATE 2  COST — Dukascopy half-spreads (conservative; FTMO measured 3-7x tighter)")
    print("=" * 76)
    rt = g.half_o_bp + g.half_c_bp
    print(f"  entry 09:00 half {g.half_o_bp.median():.2f} bp   exit 15:00 half "
          f"{g.half_c_bp.median():.2f} bp   ROUND TRIP median {rt.median():.2f} bp")
    edge = g.cfd_bp.mean()
    print(f"  edge {edge:+.2f} bp / round trip {rt.median():.2f} bp = {edge / rt.median():.1f}x")
    print(f"  standing rule needs >= 5x  ->  {'PASS' if edge / rt.median() >= 5 else 'FAIL'}"
          f"   (>= 10x -> {'PASS' if edge / rt.median() >= 10 else 'FAIL'})")
    print(f"  net edge after Dukascopy cost: {edge - rt.median():+.2f} bp/event")
