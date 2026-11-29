"""Coverage ledger: what of the agreed 27-instrument scope is held vs still to fetch.

A "held year" is a complete calendar year of 1-min bid+ask on disk. Complete years are
usable as independent blocks even when non-contiguous, because the signal only needs
(t-1 close, t's price 30m before close, t's close) - so a year costs one usable day at
its start, not the whole block.

Sources scanned:
  data/duka_mim/{SYM}/{YEAR}.parquet   - the (rate-limited) pull
  data/{pair}_bid_1m.parquet + _ask    - dedicated FX pulls
  data/duka_wti_days/*.parquet         - per-day WTI
"""
from __future__ import annotations

import glob
import os
from collections import defaultdict

import pandas as pd

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
END_YEAR = 2026
MIN_DAYS = 200  # a year counts as complete at >=200 trading days

# sym -> (label, sleeve, first available year)
SCOPE = {
    "ES": ("S&P 500", "equity", 2011), "NQ": ("Nasdaq 100", "equity", 2011),
    "YM": ("Dow 30", "equity", 2013), "ER": ("Russell 2000", "equity", 2018),
    "DA": ("DAX", "equity", 2013), "XX": ("EURO STOXX 50", "equity", 2011),
    "CF": ("CAC 40", "equity", 2011), "FT": ("FTSE 100", "equity", 2011),
    "EN": ("Nikkei 225", "equity", 2011), "XP": ("ASX 200", "equity", 2013),
    "IB": ("IBEX 35", "equity", 2012), "SW": ("SMI", "equity", 2011),
    "EO": ("AEX", "equity", 2013), "II": ("FTSE MIB", "equity", 2010),
    "GC": ("Gold", "commodity", 2003), "SV": ("Silver", "commodity", 2003),
    "HG": ("Copper", "commodity", 2012), "CL": ("WTI Crude", "commodity", 2011),
    "NG": ("Nat Gas", "commodity", 2012),
    "AD": ("AUD", "currency", 2003), "BP": ("GBP", "currency", 2003),
    "CD": ("CAD", "currency", 2003), "EC": ("EUR", "currency", 2003),
    "JY": ("JPY", "currency", 2003), "ME": ("MXN", "currency", 2007),
    "NZ": ("NZD", "currency", 2003), "SF": ("CHF", "currency", 2003),
}

FX_FILES = {
    "EC": "eurusd", "BP": "gbpusd", "JY": "usdjpy", "AD": "audusd",
    "NZ": "nzdusd", "CD": "usdcad", "SF": "usdchf",
}


def held_years() -> dict[str, set[int]]:
    held: dict[str, set[int]] = defaultdict(set)

    # 1. duka_mim year files
    for f in glob.glob(os.path.join(D, "duka_mim", "*", "*.parquet")):
        sym = os.path.basename(os.path.dirname(f))
        year = int(os.path.basename(f).split(".")[0])
        try:
            t = pd.to_datetime(pd.read_parquet(f, columns=["time"])["time"])
        except Exception:
            continue
        if t.dt.date.nunique() >= MIN_DAYS:
            held[sym].add(year)

    # 2. dedicated FX bid/ask pairs
    for sym, pair in FX_FILES.items():
        b = os.path.join(D, f"{pair}_bid_1m.parquet")
        a = os.path.join(D, f"{pair}_ask_1m.parquet")
        if not (os.path.exists(b) and os.path.exists(a)):
            continue
        t = pd.to_datetime(pd.read_parquet(b, columns=["open_time"])["open_time"])
        per_year = t.groupby(t.dt.year).apply(lambda s: s.dt.date.nunique())
        for year, ndays in per_year.items():
            if ndays >= MIN_DAYS:
                held[sym].add(int(year))

    # 3. per-day WTI
    g = glob.glob(os.path.join(D, "duka_wti_days", "*.parquet"))
    by_year: dict[int, int] = defaultdict(int)
    for f in g:
        by_year[int(os.path.basename(f)[:4])] += 1
    for year, n in by_year.items():
        if n >= MIN_DAYS:
            held["CL"].add(year)

    return held


def main() -> None:
    held = held_years()
    rows, tot_have, tot_need, tot_req = [], 0, 0, 0

    for sym, (label, sleeve, first) in SCOPE.items():
        target = set(range(first, END_YEAR + 1))
        have = held.get(sym, set()) & target
        need = sorted(target - have)
        # ~260 weekdays/yr, x2 sides; 2026 is a partial year
        reqs = sum((160 if y == END_YEAR else 260) * 2 for y in need)
        rows.append((sleeve, sym, label, len(target), len(have), len(need), reqs))
        tot_have += len(have)
        tot_need += len(need)
        tot_req += reqs

    print(f"{'sleeve':<10}{'sym':<5}{'instrument':<16}{'target':>7}{'have':>6}{'need':>6}{'requests':>10}")
    print("-" * 62)
    for sleeve in ("equity", "commodity", "currency"):
        for r in [x for x in rows if x[0] == sleeve]:
            print(f"{r[0]:<10}{r[1]:<5}{r[2]:<16}{r[3]:>7}{r[4]:>6}{r[5]:>6}{r[6]:>10,}")
        sub = [x for x in rows if x[0] == sleeve]
        print(f"{'':<10}{'':<5}{'-- subtotal':<16}{sum(x[3] for x in sub):>7}"
              f"{sum(x[4] for x in sub):>6}{sum(x[5] for x in sub):>6}{sum(x[6] for x in sub):>10,}")
        print()
    print("-" * 62)
    print(f"{'TOTAL':<31}{tot_have + tot_need:>7}{tot_have:>6}{tot_need:>6}{tot_req:>10,}")
    print()
    print(f"instrument-years held : {tot_have}")
    print(f"instrument-years short: {tot_need}")
    print(f"requests to close gap : {tot_req:,}")
    for rate, name in ((1.0, "1 req/s (polite)"), (2.0, "2 req/s")):
        print(f"   at {name:<18} ~{tot_req / rate / 3600:6.1f} h")


if __name__ == "__main__":
    main()
