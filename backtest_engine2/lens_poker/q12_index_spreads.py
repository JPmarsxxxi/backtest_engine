"""Poker lens: measure the rake on the 17 non-FX tables that showed structure.

q10 found the strongest daily mean reversion in the equity indices, not in FX - but every
one of them sits in the 93 FTMO symbols whose spec snapshot recorded spread_pts = 0
because that audit ran with the market shut. Structure measured, cost unknown, so they
cannot be compared to FX at all.

Same method that produced the FX numbers (x029f): connect to the terminal, pull ~10 days
of tick history per symbol, half_bp = (ask-bid)/mid*1e4/2 per tick, median per UTC hour.

READ-ONLY. Tick history only. No orders, no account modification.

Commission is NOT obtainable this way - MT5 does not expose it in the symbol spec, and
the Cash II group has no deal history to read. US500.cash was separately verified at $0
on 10 real deals; the rest stay unknown and must be flagged, never assumed.
"""
import os
import sys
import time as _t
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    print("MetaTrader5 package not installed"); sys.exit(1)

# daily-panel name -> candidate FTMO symbol names (probed in order)
TARGETS = {
    "US500":  ["US500.cash"], "US100": ["US100.cash"], "US30": ["US30.cash"],
    "US2000": ["US2000.cash"], "GER40": ["GER40.cash"], "UK100": ["UK100.cash"],
    "JP225":  ["JP225.cash"], "EU50": ["EU50.cash"], "FRA40": ["FRA40.cash"],
    "AUS200": ["AUS200.cash"], "HK50": ["HK50.cash"], "SPA35": ["SPN35.cash", "SPA35.cash"],
    "SWI20":  ["SUI20.cash", "SWI20.cash", "CHE20.cash"], "N25": ["N25.cash"],
    "USOIL":  ["USOIL.cash"], "UKOIL": ["UKOIL.cash"], "NATGAS": ["NATGAS.cash"],
    "XAUUSD": ["XAUUSD"], "XAGUSD": ["XAGUSD"],
}
DAYS = 10
OUT = "lens_poker/q12_index_spreads.parquet"

if not mt5.initialize():
    print("INIT FAIL:", mt5.last_error())
    sys.exit(1)
ai = mt5.account_info()
print("connected:", ai.server, "| login", ai.login, "| READ-ONLY tick pull")

rows, resolved, missing = [], {}, []
for panel, cands in TARGETS.items():
    sym = next((c for c in cands if mt5.symbol_info(c) is not None), None)
    if sym is None:
        missing.append(panel)
        print(f"  {panel}: no matching symbol among {cands}")
        continue
    resolved[panel] = sym
    mt5.symbol_select(sym, True)
    _t.sleep(0.4)
    tick = mt5.symbol_info_tick(sym)
    if tick is None or tick.time == 0:
        print(f"  {panel} ({sym}): no tick")
        continue
    off_h = round((tick.time - _t.time()) / 3600)          # server tz offset
    snow = datetime.utcfromtimestamp(tick.time)
    ticks = None
    for attempt in range(3):
        try:
            ticks = mt5.copy_ticks_range(sym, snow - timedelta(days=DAYS),
                                         snow + timedelta(hours=2), mt5.COPY_TICKS_INFO)
            break
        except Exception as ex:
            print(f"  {panel}: retry {attempt} ({ex})", flush=True); _t.sleep(1.0)
    if ticks is None or len(ticks) == 0:
        print(f"  {panel} ({sym}): no ticks ({mt5.last_error()})")
        continue
    df = pd.DataFrame(ticks)
    df = df[(df.bid > 0) & (df.ask > df.bid)]
    if df.empty:
        print(f"  {panel} ({sym}): no two-sided ticks")
        continue
    mid = (df.ask + df.bid) / 2
    df = df.assign(half_bp=(df.ask - df.bid) / mid * 1e4 / 2,
                   utc_hr=pd.to_datetime(df.time - off_h * 3600, unit="s", utc=True).dt.hour,
                   dow=pd.to_datetime(df.time - off_h * 3600, unit="s", utc=True).dt.dayofweek)
    df = df[df.dow < 5]
    for hh in range(24):
        x = df[df.utc_hr == hh]["half_bp"]
        if len(x) < 20:
            continue
        rows.append(dict(panel=panel, symbol=sym, hour=hh, med_half_bp=float(x.median()),
                         p25=float(x.quantile(.25)), p75=float(x.quantile(.75)), n=int(len(x))))
    print(f"  {panel} ({sym}): {len(df):,} ticks, median half {df.half_bp.median():.3f}bp")

mt5.shutdown()

if not rows:
    print("\nnothing measured")
    sys.exit(0)

S = pd.DataFrame(rows)
S.to_parquet(OUT, index=False)
print(f"\nsaved {OUT}: {S.panel.nunique()} symbols, {len(S)} symbol-hours")
if missing:
    print("not found on this account:", missing)

print("\n=== median half-spread by symbol (bp), and its hour profile range ===")
z = S.groupby(["panel", "symbol"]).med_half_bp.agg(["median", "min", "max"])
z["dear_over_cheap"] = z["max"] / z["min"]
print(z.round(3).to_string())
