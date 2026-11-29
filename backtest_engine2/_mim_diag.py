"""Two diagnostics on the weak measured edge.

(1) STALENESS. events_for fills each target minute with the last print at or before it, allowing
    up to 15 minutes of slack. Any session where that bites measures r_ROD and r_LH over the wrong
    windows (45 min instead of 30), diluting the signal toward zero. Measure how often it bites.

(2) SESSION HOURS. EN flips sign significantly in both directions (-2.71 t=-3.33 in-paper, +2.05
    after), which real effects do not do. EN was mapped to the Tokyo cash calendar (close 15:00
    JST) but Dukascopy's JPNIDXJPY may quote against the SGX/OSE futures session, which runs
    later. If so its "close" is mid-session. Check each instrument's ACTUAL last quoted minute
    against the exchange calendar close we assumed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import exchange_calendars as xc

import data_hygiene as dh

warnings.filterwarnings("ignore")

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


def session_closes(cal_code, tz):
    cal = xc.get_calendar(cal_code)
    cl = cal.schedule["close"].dt.tz_convert(tz)
    cmin = cl.dt.hour * 60 + cl.dt.minute
    modal = cmin.groupby(cl.dt.year).transform(lambda s: s.mode().iloc[0])
    reg = cmin == modal
    return pd.Series(cmin[reg].values, index=cl[reg].dt.date)


def main() -> None:
    stale_rows, sess_rows = [], []

    for sym, (label, tz, cal_code) in INDEX.items():
        df = dh.load_mid_panel(sym)[["mid_c"]].dropna()
        loc = df.index.tz_convert(tz)
        df = df.assign(session=loc.date, lmin=loc.hour * 60 + loc.minute)
        closes = session_closes(cal_code, tz)
        f = df[df["session"].isin(closes.index)].copy()
        f["close_min"] = f["session"].map(closes).values
        f["to_close"] = f["close_min"] - f["lmin"]

        # (2) where does this instrument ACTUALLY stop quoting, relative to the assumed close?
        last = f.groupby("session")["lmin"].max() - f.groupby("session")["close_min"].first()
        first = f.groupby("session")["lmin"].min() - f.groupby("session")["close_min"].first()
        sess_rows.append({
            "sym": sym, "index": label, "assumed_close": f["close_min"].mode().iloc[0],
            "last_quote_vs_close": last.median(),   # 0 = quotes right up to the close
            "first_quote_vs_close": first.median(),
            "quotes_after_close_pct": (last > 5).mean() * 100,
            "sessions": f["session"].nunique(),
        })

        # (1) how stale is the print that actually fills each target?
        row = {"sym": sym}
        for name, off in OFFSETS.items():
            sub = f[(f.to_close >= off) & (f.to_close < off + STALENESS)]
            if sub.empty:
                row[f"{name}_med_lag"] = np.nan
                row[f"{name}_stale>2m_pct"] = np.nan
                continue
            filled = sub.groupby("session").tail(1)
            lag = filled["to_close"] - off          # 0 = exact minute, >0 = that many min early
            row[f"{name}_med_lag"] = lag.median()
            row[f"{name}_stale>2m_pct"] = (lag > 2).mean() * 100
        stale_rows.append(row)

    print("=" * 96)
    print("(2) SESSION HOURS - minutes relative to the exchange close we assumed")
    print("    last_quote_vs_close ~0  => the CFD stops at the cash close (our assumption holds)")
    print("    last_quote_vs_close >0  => it keeps quoting AFTER; our 'close' is mid-session")
    print("=" * 96)
    s = pd.DataFrame(sess_rows).set_index("sym")
    print(s.to_string(float_format=lambda v: f"{v:.1f}"))

    print()
    print("=" * 96)
    print("(1) STALENESS - how early is the print that fills each target, in minutes")
    print("    med_lag 0 => exact minute available; >0 => the window is measured too long")
    print("=" * 96)
    st = pd.DataFrame(stale_rows).set_index("sym")
    print(st.to_string(float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
