"""Bank the MEASURED half-spread at the two stamps #037 actually trades. 2013+.

Costs must be time-varying at the clock times a strategy trades (PROTOCOL §6, born from #016's flat
assumption being 2-7x too low). This book crosses exactly two quotes per event:
    ENTRY  18:05 NY on the eve      (the swap-free reopen, live: overnight_live_v2.py:34)
    EXIT   09:30 NY the next day    (the cash open)

COVERAGE, measured not assumed (_duka_us500_session.py):
    09:30 exit  quoted from 2013  (2012 and earlier: ask is a byte-copy of bid, 0% two-sided)
    18:05 entry PATCHY 2013-2017, consistent from 2018. Per-eve measured rate by year:
           2013 62%, 2014 88%, 2015 25%, 2016 0%, 2017 0%, then 75-100% from 2018.
           (An earlier note here claimed overnight quoting simply "starts in 2018" — that was
           over-generalised from three single-day probes in Oct 2015/16/17 that landed in gaps.
           2013-06-18 and 2014-03-18 do carry real overnight ticks. Corrected 2026-08-14.)

So 2013-2017 has a measured EXIT but only intermittent measured ENTRY. Per the user's choice (option b) the entry
is backfilled — but NOT with a flat 2018-26 median, which would understate those years badly:
spreads tightened secularly (1.34 bp half in 2013 -> 0.42 in 2025). Instead the backfill is SCALED
by the level we do measure in that year:

    entry_half(y) = median_entry(2018-26) * [ median_exit(y) / median_exit(2018-26) ]

i.e. the 09:30 spread we can see anchors the level, and the 18:05/09:30 RATIO (the reopen premium,
measured over 2018-26) supplies the shape. Every backfilled row is flagged so the engine run can be
re-read on measured-only rows if that ratio is ever doubted.

Bars with v == 0 are PADDING (a stale print repeated), not quotes, and are rejected.
Level note: Dukascopy runs slightly wider than FTMO on this instrument (0.42 vs 0.39 bp half, 2025),
so charging Dukascopy as-is is mildly conservative. That is the user's choice (option a).

Output: data/x037_spread_stamps.parquet
        [eve_date, exit_date, entry_half_bp, exit_half_bp, entry_measured, exit_measured]
"""
import httpx
import numpy as np
import pandas as pd

from _x037_entrytime import get_day, quote_at

START = "2013-01-01"


if __name__ == "__main__":
    cal = pd.read_parquet("data/macro_event_calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    fomc = set(cal.loc[cal.event == "FOMC", "date"])

    px = pd.read_parquet("data/spy_daily.parquet")
    px = px[(px.index >= START) & (px.index < "2026-08-14")]
    idx = px.index
    nxt = pd.Series(idx, index=idx).shift(-1)
    eves = list(idx[nxt.isin(fomc).values & nxt.notna().values])
    print(f"FOMC eves {START}+: {len(eves)}")

    rows = []
    with httpx.Client(follow_redirects=True) as client:
        for k, t in enumerate(eves):
            nx = idx[idx.get_loc(t) + 1]
            qe = quote_at(get_day(client, t), t, 18, 5)
            qx = quote_at(get_day(client, nx), nx, 9, 30)
            rows.append({"eve_date": t, "exit_date": nx,
                         "entry_half_bp": qe["half_bp"] if qe else np.nan,
                         "exit_half_bp": qx["half_bp"] if qx else np.nan})
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(eves)}", flush=True)

    r = pd.DataFrame(rows)
    r["entry_measured"] = r.entry_half_bp.notna()
    r["exit_measured"] = r.exit_half_bp.notna()
    yr = r.eve_date.dt.year
    modern = yr >= 2018

    med_entry_m = r.loc[modern, "entry_half_bp"].median()
    med_exit_m = r.loc[modern, "exit_half_bp"].median()
    ratio = med_entry_m / med_exit_m
    print(f"\n2018-26 measured: entry {med_entry_m:.3f} bp, exit {med_exit_m:.3f} bp "
          f"-> reopen premium ratio {ratio:.2f}x")

    # 3 early-2013 events have no measured EXIT either. Backfill from that year's measured median
    # (2013 has 5 measured exits, so the anchor is real) rather than dropping them: availability is
    # unrelated to the outcome, but dropping rows is still a selection, and keeping them flagged
    # lets the metrics stage re-read the result on measured-only rows.
    exit_by_yr_measured = r[r.exit_measured].groupby(r.loc[r.exit_measured, "eve_date"].dt.year)["exit_half_bp"].median()
    need_x = r.exit_half_bp.isna()
    r.loc[need_x, "exit_half_bp"] = yr[need_x].map(exit_by_yr_measured).values
    print(f"backfilled {int(need_x.sum())} exit spreads (that year's measured 09:30 median)")

    # scaled backfill for rows with no measured entry
    exit_by_yr = r.groupby(yr)["exit_half_bp"].median()
    need = r.entry_half_bp.isna()
    r.loc[need, "entry_half_bp"] = ratio * yr[need].map(exit_by_yr).values
    # a year with no measured exit either cannot be rescued -> leave NaN, engine cell must reject it
    print(f"backfilled {int(need.sum())} entry spreads (scaled by that year's measured 09:30 level)")

    r.to_parquet("data/x037_spread_stamps.parquet", index=False)
    print(f"\nsaved data/x037_spread_stamps.parquet  {len(r)} events")
    print(f"still missing entry: {int(r.entry_half_bp.isna().sum())}   "
          f"missing exit: {int(r.exit_half_bp.isna().sum())}")

    print(f"\n{'year':<6} {'n':>3} {'entry bp':>9} {'exit bp':>9} {'round trip':>11} {'measured entry':>15}")
    for y, g in r.groupby(yr):
        print(f"{y:<6} {len(g):>3} {g.entry_half_bp.median():>9.2f} {g.exit_half_bp.median():>9.2f} "
              f"{(g.entry_half_bp + g.exit_half_bp).median():>11.2f} {g.entry_measured.mean():>14.0%}")
    print(f"\nALL    {len(r):>3} {r.entry_half_bp.median():>9.2f} {r.exit_half_bp.median():>9.2f} "
          f"{(r.entry_half_bp + r.exit_half_bp).median():>11.2f}"
          f"   (the flat assumption was 0.80 bp round trip)")
