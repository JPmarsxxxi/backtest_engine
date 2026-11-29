"""#039 cost, priced AT THE TRADE MINUTE per release day.

data-hygiene.md standing rule 3: clock-anchored signals are maximum-risk; spread must be modeled
at the trade minute, NEVER as a daily median. #039 is exactly that class (10:30 ET scheduled
release, entry 10:45, exit 12:00), so the 14-day median used earlier is not admissible.

Reads pinned ticks (usoil_ticks.parquet) + the VALIDATED EIA calendar, and prices each release
day's entry and exit minute individually.
"""
import numpy as np
import pandas as pd

SCRATCH = r"C:\Users\User\AppData\Local\Temp\claude\C--Users-User-finding-alphas\c7b72fd6-9902-4713-bf41-82d4b3bedf8e\scratchpad"
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
NY = "America/New_York"
EDGE = 7.82          # bp, net of placebo, the honest cell from _arcC_verdict.py

# ---- validated release calendar (NOT "every Wednesday") -------------------------------------
cal = pd.read_parquet(rf"{DATA}\arcC_release_days.parquet")
col = [c for c in cal.columns if "rel" in c.lower() or "date" in c.lower()][0]
rel = pd.to_datetime(cal[col])
if rel.dt.tz is not None:
    rel = rel.dt.tz_convert(NY)
rel_days = set(rel.dt.date)
print(f"validated release days in calendar: {len(rel_days)}  "
      f"({min(rel_days)} -> {max(rel_days)})")

# ---- pinned ticks ---------------------------------------------------------------------------
t = pd.read_parquet(rf"{SCRATCH}\usoil_ticks.parquet")
t["ny"] = t.ts.dt.tz_convert(NY)
t["mid"] = (t.bid + t.ask) / 2
t["half_bp"] = (t.ask - t.bid) / t.mid * 1e4 / 2
t = t[t.half_bp.between(0, 500)]
t["date"] = t.ny.dt.date
t["hm"] = t.ny.dt.hour * 60 + t.ny.dt.minute
print(f"ticks: {len(t):,}  {t.ny.min().date()} -> {t.ny.max().date()}")

overlap = sorted(rel_days & set(t.date))
print(f"release days covered by the tick window: {len(overlap)}\n")

# ---- price each release day AT ITS OWN trade minutes -----------------------------------------
ENTRY_M, EXIT_M = 10 * 60 + 45, 12 * 60          # 10:45 and 12:00 ET


def at_minute(day_df, minute):
    """Half-spread in the single minute the trade is placed."""
    s = day_df[day_df.hm == minute].half_bp
    return s.median() if len(s) else np.nan


rows = []
for d in overlap:
    day = t[t.date == d]
    e, x = at_minute(day, ENTRY_M), at_minute(day, EXIT_M)
    if np.isnan(e) or np.isnan(x):
        continue
    rows.append({"date": d, "entry_half": e, "exit_half": x, "rt": e + x})

r = pd.DataFrame(rows)
print(f"release days with ticks at BOTH trade minutes: {len(r)}\n")

print(f"{'date':<12}{'entry':>8}{'exit':>8}{'rt bp':>8}{'edge/cost':>11}")
for _, v in r.iterrows():
    print(f"{str(v.date):<12}{v.entry_half:>8.2f}{v.exit_half:>8.2f}{v.rt:>8.2f}"
          f"{EDGE / v.rt:>10.2f}x")

print("\n" + "=" * 66)
print("#039 — cost at the trade minute (data-hygiene rule 3)")
print("=" * 66)
print(f"round trip:  median {r.rt.median():.2f} bp | mean {r.rt.mean():.2f} | "
      f"min {r.rt.min():.2f} | max {r.rt.max():.2f}  ({r.rt.max()/r.rt.min():.1f}x range)")
print(f"edge/cost:   median {EDGE/r.rt.median():.2f}x | "
      f"BEST day {EDGE/r.rt.min():.2f}x | worst day {EDGE/r.rt.max():.2f}x")
print(f"release days clearing the 5x bar: {(EDGE / r.rt >= 5).sum()} of {len(r)}")
print()
print("The honest per-trade figure is what a trader actually pays each time, so the")
print("mean round trip is the right summary, not the median:")
print(f"  edge {EDGE:+.2f} bp / mean cost {r.rt.mean():.2f} bp = {EDGE/r.rt.mean():.2f}x   (bar 5x)")

# regime check - is the cost stable over the year, or does it step?
r["month"] = pd.to_datetime(r.date).dt.to_period("M")
print("\nby month (is the cost stationary?):")
for m, g in r.groupby("month"):
    print(f"  {m}  rt {g.rt.mean():6.2f} bp   n={len(g)}")
