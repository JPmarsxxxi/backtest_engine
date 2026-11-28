"""Measure the spread each index actually pays, in its own final 30 minutes.

The daily median spread is not the cost of this strategy: every trade happens inside the last
30 minutes before the close. If the spread widens into the close, the daily median understates
the true cost and instruments that looked viable are not.

Close times are the "common trading hours" of the underlying cash market (paper Table 1),
expressed in each exchange's local timezone so DST is handled correctly.
"""
from __future__ import annotations

import warnings

import pandas as pd

import data_hygiene as dh

warnings.filterwarnings("ignore")

# sym -> (label, tz, close hour, close minute)
INDEX = {
    "ES": ("S&P 500", "America/New_York", 16, 0),
    "NQ": ("Nasdaq 100", "America/New_York", 16, 0),
    "YM": ("Dow 30", "America/New_York", 16, 0),
    "ER": ("Russell 2000", "America/New_York", 16, 0),
    "DA": ("DAX", "Europe/Berlin", 17, 30),
    "XX": ("EURO STOXX 50", "Europe/Berlin", 17, 30),
    "CF": ("CAC 40", "Europe/Paris", 17, 30),
    "IB": ("IBEX 35", "Europe/Madrid", 17, 30),
    "II": ("FTSE MIB", "Europe/Rome", 17, 30),
    "EO": ("AEX", "Europe/Amsterdam", 17, 30),
    "SW": ("SMI", "Europe/Zurich", 17, 30),
    "FT": ("FTSE 100", "Europe/London", 16, 30),
    "EN": ("Nikkei 225", "Asia/Singapore", 14, 0),
    "XP": ("ASX 200", "Australia/Sydney", 16, 0),
}

EDGE_BP = 6.86 / 252 * 1e2  # paper Table 6, equity eta(r_ROD): 6.86%/yr over ~252 round trips


def window_stats(sym: str, tz: str, ch: int, cm: int) -> dict | None:
    try:
        df = dh.load_mid_panel(sym)
    except Exception:
        return None
    s = df["half_c_bp"].dropna()
    if s.empty:
        return None

    loc = s.index.tz_convert(tz)
    mins = loc.hour * 60 + loc.minute
    close = ch * 60 + cm

    last30 = (mins >= close - 30) & (mins < close)     # the trading window
    signal = (mins >= close - 60) & (mins < close - 30)  # the SLH window, for contrast

    if last30.sum() < 500:
        return None
    return {
        "day": float(s.median()),
        "lh": float(s[last30].median()),
        "slh": float(s[signal].median()) if signal.sum() > 100 else float("nan"),
        "n": int(last30.sum()),
    }


def main() -> None:
    print(f"{'sym':<4}{'index':<15}{'day bp':>8}{'LH bp':>8}{'change':>9}"
          f"{'LH r/t':>8}{'edge':>7}{'NET':>8}  verdict")
    print("-" * 78)
    rows = []
    for sym, (label, tz, ch, cm) in INDEX.items():
        st = window_stats(sym, tz, ch, cm)
        if st is None:
            print(f"{sym:<4}{label:<15}{'no data in window':>40}")
            continue
        rt = 2 * st["lh"]
        net = EDGE_BP - rt
        rows.append((net, sym, label, st, rt))
    rows.sort(reverse=True)
    for net, sym, label, st, rt in rows:
        chg = (st["lh"] / st["day"] - 1) * 100
        verdict = "viable" if net > 0 else "dead"
        print(f"{sym:<4}{label:<15}{st['day']:>8.2f}{st['lh']:>8.2f}{chg:>8.0f}%"
              f"{rt:>8.2f}{EDGE_BP:>7.2f}{net:>8.2f}  {verdict}")
    print("-" * 78)
    alive = [r for r in rows if r[0] > 0]
    print(f"{len(alive)} of {len(rows)} indices clear costs using the ACTUAL close-window spread")
    if alive:
        print("survivors:", ", ".join(f"{r[1]} ({r[0]:+.2f}bp)" for r in alive))


if __name__ == "__main__":
    main()
