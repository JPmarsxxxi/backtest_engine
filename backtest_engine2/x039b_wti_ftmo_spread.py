"""Measure FTMO's real USOIL.cash spread by NY hour, from tick history.

#039 (EIA arc) was killed at edge/cost 1.0x using a Dukascopy round trip of 7.78 bp, with the log
noting "FTMO's WTI spread is unmeasured" and that FTMO-conservative (3x tighter) would give 3.0x.
This measures it. Adapted from x029f_ftmo_spread.py (same tick-based method, read-only, no orders).

The trade is intraday around the 10:30 ET EIA print, so the 10:00-11:00 ET hours are what matter.
"""
import sys
from datetime import datetime, timedelta

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

SYMS = ["USOIL.cash", "UKOIL.cash"]
DAYS = 14
NY = "America/New_York"

if not mt5.initialize():
    print("INIT FAIL:", mt5.last_error())
    sys.exit(1)
print("connected:", mt5.account_info().server)

now = datetime.now()
rows = []
for sym in SYMS:
    info = mt5.symbol_info(sym)
    if info is None:
        print(f"{sym}: not found")
        continue
    if not info.visible:
        mt5.symbol_select(sym, True)

    ticks = mt5.copy_ticks_range(sym, now - timedelta(days=DAYS), now, mt5.COPY_TICKS_INFO)
    if ticks is None or len(ticks) == 0:
        print(f"{sym}: no ticks ({mt5.last_error()})")
        continue

    t = pd.DataFrame(ticks)
    t["ts"] = pd.to_datetime(t.time_msc, unit="ms", utc=True)
    t = t[(t.bid > 0) & (t.ask > 0)]
    t["mid"] = (t.bid + t.ask) / 2
    t["half_bp"] = (t.ask - t.bid) / t.mid * 1e4 / 2
    # server clock is UTC+2/+3; ticks are stamped UTC by time_msc, so convert honestly
    t["ny"] = t.ts.dt.tz_convert(NY)
    t["ny_hour"] = t.ny.dt.hour
    t = t[t.half_bp.between(0, 200)]

    print(f"\n{sym}: {len(t):,} ticks, {t.ts.min().date()} -> {t.ts.max().date()}")
    print(f"  median half-spread all hours: {t.half_bp.median():.3f} bp "
          f"-> round trip {t.half_bp.median()*2:.2f} bp")

    g = t.groupby("ny_hour").half_bp.agg(["median", "count"])
    for h, r in g.iterrows():
        mark = "  <-- EIA 10:30 ET" if h == 10 else ""
        print(f"    NY {h:02d}:00  half {r['median']:6.3f} bp   rt {r['median']*2:6.2f} bp   "
              f"n={int(r['count']):>7,}{mark}")

    for h in (10, 11):
        sub = t[t.ny_hour == h]
        if len(sub):
            rows.append({"symbol": sym, "ny_hour": h, "half_bp": sub.half_bp.median(),
                         "rt_bp": sub.half_bp.median() * 2, "n": len(sub)})

mt5.shutdown()

print("\n" + "=" * 62)
print("#039 RE-RUN — edge/cost with the MEASURED FTMO spread")
print("=" * 62)
EDGE = 7.82          # bp, net of placebo, follow-the-print 10:45->12:00 (the honest cell)
DUKA_RT = 7.78       # bp, what the kill actually used
print(f"edge (unchanged, from _arcC_verdict.py): {EDGE:+.2f} bp")
print(f"Dukascopy round trip used in the kill:   {DUKA_RT:.2f} bp  -> {EDGE/DUKA_RT:.2f}x")
for r in rows:
    if r["symbol"] == "USOIL.cash" and r["ny_hour"] == 10:
        print(f"FTMO MEASURED round trip (NY 10:00):     {r['rt_bp']:.2f} bp  "
              f"-> {EDGE/r['rt_bp']:.2f}x   (bar is 5x)")
print("\nFTMO-conservative assumption in the log was 3x tighter -> 3.0x. Compare above.")
