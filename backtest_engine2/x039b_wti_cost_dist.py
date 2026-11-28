"""Is a static median a fair cost for #039? Three checks:

1. How far back does FTMO tick history actually go? (can we price per-event at all?)
2. Distribution at the trade stamps - median vs mean vs upper quantiles.
3. Per-Wednesday variation - does the cost move enough that one number misleads?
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

# ---- 1. how deep is tick history? probe backwards ----
print("FTMO USOIL.cash tick-history depth probe:")
for d in (14, 30, 60, 120, 365):
    tk = mt5.copy_ticks_range("USOIL.cash", now - timedelta(days=d), now, mt5.COPY_TICKS_INFO)
    n = 0 if tk is None else len(tk)
    if n:
        first = pd.to_datetime(tk[0]["time_msc"], unit="ms", utc=True)
        print(f"  request {d:>4}d -> {n:>10,} ticks, earliest {first.date()}")
    else:
        print(f"  request {d:>4}d -> none ({mt5.last_error()})")

tk = mt5.copy_ticks_range("USOIL.cash", now - timedelta(days=365), now, mt5.COPY_TICKS_INFO)
mt5.shutdown()

t = pd.DataFrame(tk)
t["ts"] = pd.to_datetime(t.time_msc, unit="ms", utc=True)
t = t[(t.bid > 0) & (t.ask > 0)].copy()
t["mid"] = (t.bid + t.ask) / 2
t["half_bp"] = (t.ask - t.bid) / t.mid * 1e4 / 2
t = t[t.half_bp.between(0, 200)]
t["ny"] = t.ts.dt.tz_convert(NY)
t["hm"] = t.ny.dt.hour * 60 + t.ny.dt.minute
t["date"] = t.ny.dt.date
t["dow"] = t.ny.dt.dayofweek

ent = t[(t.hm >= 10 * 60 + 45) & (t.hm < 10 * 60 + 50)]
ext = t[(t.hm >= 12 * 60) & (t.hm < 12 * 60 + 5)]

# ---- 2. distribution, not just median ----
print("\nDistribution of half-spread at the trade stamps (bp):")
print(f"{'':<8}{'n':>8}{'med':>8}{'mean':>8}{'p75':>8}{'p90':>8}{'p99':>8}{'max':>8}")
for lab, s in (("entry", ent.half_bp), ("exit", ext.half_bp)):
    print(f"{lab:<8}{len(s):>8,}{s.median():>8.2f}{s.mean():>8.2f}"
          f"{s.quantile(.75):>8.2f}{s.quantile(.90):>8.2f}"
          f"{s.quantile(.99):>8.2f}{s.max():>8.2f}")

EDGE = 7.82
rt_med = ent.half_bp.median() + ext.half_bp.median()
rt_mean = ent.half_bp.mean() + ext.half_bp.mean()
rt_p75 = ent.half_bp.quantile(.75) + ext.half_bp.quantile(.75)
print(f"\nedge/cost on median {EDGE/rt_med:.2f}x | on MEAN {EDGE/rt_mean:.2f}x | "
      f"on p75 {EDGE/rt_p75:.2f}x")

# ---- 3. per-Wednesday variation ----
print("\nPer-Wednesday round trip (entry median + exit median that day):")
rows = []
for d in sorted(set(ent[ent.dow == 2].date) & set(ext[ext.dow == 2].date)):
    e = ent[(ent.date == d)].half_bp.median()
    x = ext[(ext.date == d)].half_bp.median()
    rows.append((d, e + x))
    print(f"  {d}   rt {e+x:5.2f} bp   edge/cost {EDGE/(e+x):.2f}x")
if rows:
    r = np.array([v for _, v in rows])
    print(f"\n  across {len(r)} release days: rt {r.min():.2f} - {r.max():.2f} bp "
          f"(spread of {r.max()/r.min():.2f}x)")
    print(f"  edge/cost range {EDGE/r.max():.2f}x - {EDGE/r.min():.2f}x   (bar 5x)")
