"""Find the first year Dukascopy's USA500IDXUSD ASK feed is GENUINELY two-sided.

The depth probe showed 2012 with a half-spread of exactly 0.00 -> ask == bid -> the "ask" file is a
copy of the bid, not a quote. That is the #016 bid-only failure mode (alpha log 2026-07-15), and a
zero-spread cost input would silently hand the strategy free execution.

Test: for one week per year, what SHARE of 1-min bars have ask > bid? A real quote feed is ~100%.
"""
import time

import pandas as pd

from _duka_us500_depth import fetch

import httpx


def week(client, y, m, days):
    rows = []
    for d in days:
        b = fetch(client, y, m, d, "BID")
        time.sleep(1.5)
        a = fetch(client, y, m, d, "ASK")
        time.sleep(1.5)
        if not isinstance(b, pd.DataFrame) or not isinstance(a, pd.DataFrame):
            continue
        j = pd.merge(b[["ts", "c"]], a[["ts", "c"]], on="ts", suffixes=("_b", "_a"))
        rows.append(j)
    return pd.concat(rows) if rows else None


if __name__ == "__main__":
    with httpx.Client(follow_redirects=True) as client:
        print(f"{'year':<6} {'bars':>7} {'ask>bid':>9} {'med half bp':>12} {'p90 half bp':>12}")
        for y in (2012, 2013, 2014, 2015, 2016, 2019, 2022, 2025):
            j = week(client, y, 5, (10, 11, 12))          # 3 days, mid-June
            if j is None or not len(j):
                print(f"{y:<6} no data")
                continue
            mid = (j.c_b + j.c_a) / 2
            half = (j.c_a - j.c_b) / mid * 1e4 / 2
            print(f"{y:<6} {len(j):>7,} {(j.c_a > j.c_b).mean():>8.1%} "
                  f"{half.median():>12.2f} {half.quantile(.90):>12.2f}")
