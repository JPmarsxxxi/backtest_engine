"""#039's surviving cell trades 10:45 -> 12:00 ET. Price the ACTUAL stamps, not hour medians.

Round trip = half-spread paid entering at 10:45 + half-spread paid exiting at 12:00.
Also prices the 10:29-10:45 print window, since spreads widen into a scheduled release.
"""
import sys
from datetime import datetime, timedelta

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

NY = "America/New_York"

if not mt5.initialize():
    print("INIT FAIL:", mt5.last_error()); sys.exit(1)

now = datetime.now()
t = pd.DataFrame(mt5.copy_ticks_range("USOIL.cash", now - timedelta(days=14), now,
                                      mt5.COPY_TICKS_INFO))
mt5.shutdown()

t["ts"] = pd.to_datetime(t.time_msc, unit="ms", utc=True)
t = t[(t.bid > 0) & (t.ask > 0)].copy()
t["mid"] = (t.bid + t.ask) / 2
t["half_bp"] = (t.ask - t.bid) / t.mid * 1e4 / 2
t = t[t.half_bp.between(0, 200)]
t["ny"] = t.ts.dt.tz_convert(NY)
t["hm"] = t.ny.dt.hour * 60 + t.ny.dt.minute
t["dow"] = t.ny.dt.dayofweek

print(f"USOIL.cash  {len(t):,} ticks  {t.ny.min().date()} -> {t.ny.max().date()}")
weds = sorted(t[t.dow == 2].ny.dt.date.unique())
print(f"Wednesdays (EIA release days) in window: {weds}\n")


def win(df, a, b, label):
    s = df[(df.hm >= a) & (df.hm < b)]
    if not len(s):
        print(f"  {label:<28} no ticks")
        return np.nan
    print(f"  {label:<28} half {s.half_bp.median():6.3f} bp   n={len(s):>7,}")
    return s.half_bp.median()


print("ALL DAYS in window:")
e_all = win(t, 10 * 60 + 45, 10 * 60 + 50, "entry 10:45-10:50")
x_all = win(t, 12 * 60, 12 * 60 + 5, "exit  12:00-12:05")
win(t, 10 * 60 + 29, 10 * 60 + 45, "print window 10:29-10:45")

wed = t[t.dow == 2]
print("\nWEDNESDAYS ONLY (actual EIA release days):")
e_wed = win(wed, 10 * 60 + 45, 10 * 60 + 50, "entry 10:45-10:50")
x_wed = win(wed, 12 * 60, 12 * 60 + 5, "exit  12:00-12:05")
win(wed, 10 * 60 + 29, 10 * 60 + 31, "at the print 10:29-10:31")

print("\n" + "=" * 64)
print("#039 — edge/cost on the ACTUAL trade stamps")
print("=" * 64)
EDGE = 7.82
for label, e, x in (("all days", e_all, x_all), ("Wednesdays only", e_wed, x_wed)):
    if np.isnan(e) or np.isnan(x):
        continue
    rt = e + x
    print(f"{label:<18} round trip {rt:5.2f} bp   edge/cost {EDGE/rt:.2f}x   (bar 5x)")
print(f"\nfor reference, the kill used Dukascopy 7.78 bp -> {EDGE/7.78:.2f}x")
print(f"edge needed to clear 5x at the measured cost: {5*(e_all+x_all):.1f} bp "
      f"(measured edge is {EDGE:.2f})")
