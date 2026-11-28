"""x037 — STEP 3 (raw). Is there ANY signal in event-eve overnight returns?

Step 1 hypothesis: a change in the scheduled-announcement calendar (whether the next session opens into
an FOMC / CPI / NFP release) predicts the overnight index return, because investors demand compensation
for carrying market risk into a known, dated resolution of macro uncertainty.
  Savor & Wilson (JFQA 2013 / RFS 2014) — announcement risk premium.
  Lucca & Moench (JF 2015) — pre-FOMC drift (decayed post-2015 per Kurov et al; Step 5 will test that).

Step 2 expression: indicator variable, zero parameters.
  signal(night T) = 1 if session T+1 is an FOMC / CPI / NFP day, else 0.  Long SPY overnight when 1.

TWO MECHANISMS, NOT POOLED — they are different trades:
  * CPI / NFP print 08:30 ET -> an 18:05->09:30 position SPANS the release (announcement risk premium)
  * FOMC announces 14:00 ET  -> the position EXITS BEFORE the release  (pre-announcement drift)

THIS IS STEP 3 ONLY: "don't refine yet — just check there's any signal." No stability splits, no decay
windows, no per-year tables, no uniqueness — those are Steps 4-6 and only get run if this passes.
Cost: 0.80 bp round-trip, measured live on US500.cash (commission $0, confirmed 2026-08-13).
"""
import numpy as np
import pandas as pd
import overnight_rf_features as orf
from scipy import stats

COST_BP = 0.80


def five_numbers(name, r, other, years):
    """Part-0 Step 3: read return, IR, maxDD, turnover, margin — for one night-cohort."""
    n = len(r)
    if n < 20:
        print(f"  {name:<22} n={n} — too few to read")
        return
    net = r - COST_BP
    per_yr = n / years
    ann_sh = net.mean() / r.std() * np.sqrt(per_yr)
    eq = (1 + net / 1e4).cumprod()
    mdd = (eq / eq.cummax() - 1).min() * 100
    t = stats.ttest_ind(r, other, equal_var=False).statistic
    print(f"  {name:<22} n={n:<5} {r.mean():+7.2f} {net.mean():+7.2f} {net.mean() * per_yr / 100:+7.2f}% "
          f"{ann_sh:+6.2f} {mdd:+7.2f}% {per_yr:6.0f} {r.mean() / COST_BP:6.1f}x {(r > 0).mean():6.1%} {t:+6.2f}")


if __name__ == "__main__":
    px = orf.yahoo_ohlc("SPY")
    vix = orf.yahoo_ohlc("%5EVIX")["close"]
    F, on_bp, valid = orf.build_features(px, vix)
    on = on_bp[F[valid & F.notna().all(axis=1)].index].dropna()

    cal = pd.read_parquet("data/macro_event_calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()

    # night T = close(T) -> open(T+1): the event flag belongs to the NEXT session
    nxt = pd.Series(on.index, index=on.index).shift(-1)
    have = nxt.notna().values
    on, nxt = on[have], nxt[have]
    flags = pd.DataFrame({e: nxt.isin(list(g["date"])).values for e, g in cal.groupby("event")},
                         index=on.index)
    any_ev = flags.any(axis=1)
    years = (on.index.max() - on.index.min()).days / 365.25

    print(f"nights {len(on):,}  {on.index.min().date()} -> {on.index.max().date()}  ({years:.1f} yrs)")
    print(f"event-eve nights {int(any_ev.sum()):,} = {any_ev.sum() / years:.0f}/yr "
          f"({any_ev.mean():.1%} of nights)\n")

    other = on[~any_ev]
    hdr = (f"  {'cohort':<22} {'n':<5} {'gross':>7} {'net':>7} {'ret/yr':>8} {'IR':>6} "
           f"{'maxDD':>8} {'trd/yr':>6} {'edge/cost':>7} {'hit':>7} {'t':>6}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    five_numbers("non-event (baseline)", other, other, years)
    print("  -- position SPANS the 08:30 print:")
    for e in ("CPI", "NFP"):
        five_numbers(f"{e}-eve", on[flags[e]], other, years)
    five_numbers("CPI or NFP eve", on[flags["CPI"] | flags["NFP"]], other, years)
    print("  -- position EXITS BEFORE the 14:00 decision:")
    five_numbers("FOMC-eve", on[flags["FOMC"]], other, years)

    pd.DataFrame({"on_bp": on}).join(flags).to_parquet("data/x037_event_nights.parquet")
    print("\nbanked -> data/x037_event_nights.parquet")
    print("STEP 3 READ: signal present only if a cohort clears edge/cost >= 5x with a sane IR.")
