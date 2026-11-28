"""Does Dukascopy's USA500IDXUSD carry REAL quotes at 18:00 NY (the swap-free entry time)?

Why this matters (#037 Cell 3): the panel currently enters at SPY's 16:00 cash close, which sits
BEFORE the CFD's evening break, so the modelled book spans the daily rollover and owes swap
(measured -1.75 bp/night on FTMO US500.cash, vs a +13.65 bp signal). The live book enters 18:00 NY
precisely to sit AFTER the break and pay nothing (overnight_live_v2.py:34, "post-snapshot = swap-free").

If Dukascopy quotes 18:00 NY for real, we can build entry AND exit off the actual instrument at the
actual clock times, and the swap question dissolves instead of being assumed away.

The trap: bi5 candle files are dense (1440 bars/day) whether or not anything traded. A bar with
vol == 0 and open == close == prior close is PADDING, not a quote. Test both.
"""
import lzma
import struct
import time

import httpx
import pandas as pd

H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
URL = "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"
NY = "America/New_York"


def day(client, y, m, d, side):
    for a in range(4):
        try:
            r = client.get(URL.format(y=y, m=m, d=d, side=side), headers=H, timeout=90)
        except Exception:
            time.sleep(5 * (a + 1))
            continue
        if r.status_code == 200:
            if not r.content:
                return None
            raw = lzma.decompress(r.content)
            n = len(raw) // 24
            recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
            df = pd.DataFrame(recs, columns=["sec", "o", "c", "l", "h", "v"])
            for col in ("o", "c", "l", "h"):
                df[col] /= 1000.0
            df.index = pd.DatetimeIndex(
                pd.Timestamp(f"{y}-{m + 1:02d}-{d:02d}", tz="UTC")
                + pd.to_timedelta(df.sec, unit="s")).tz_convert(NY)
            return df.drop(columns="sec")
        time.sleep(5 * (a + 1))
    return None


if __name__ == "__main__":
    PROBES = [(2024, 5, 18), (2024, 5, 19), (2019, 2, 12), (2015, 9, 21)]
    with httpx.Client(follow_redirects=True) as client:
        for y, m, d in PROBES:
            b = day(client, y, m, d, "BID")
            time.sleep(1.5)
            a = day(client, y, m, d, "ASK")
            time.sleep(1.5)
            if b is None or a is None:
                print(f"{y}-{m + 1:02d}-{d:02d}: no data")
                continue
            j = b.join(a, lsuffix="_b", rsuffix="_a", how="inner")
            j["mid"] = (j.c_b + j.c_a) / 2
            j["half_bp"] = (j.c_a - j.c_b) / j.mid * 1e4 / 2
            j["live"] = j.v_b > 0                     # real ticks in the bar
            print(f"=== {j.index[0].strftime('%a %Y-%m-%d')} (NY) ===")
            print(f"    {'NY hour':>8} {'bars':>5} {'with ticks':>11} {'med half bp':>12} {'mid':>9}")
            for hh in (9, 12, 15, 16, 17, 18, 19, 20, 22):
                x = j[j.index.hour == hh]
                if not len(x):
                    print(f"    {hh:>8} {'-':>5}")
                    continue
                mark = "  <- ENTRY" if hh == 18 else ("  <- cash close" if hh == 16 else "")
                print(f"    {hh:>8} {len(x):>5} {x.live.mean():>10.0%} "
                      f"{x.half_bp.median():>12.2f} {x.mid.median():>9.1f}{mark}")
            print()
