"""Arc C / Step 3 — the EIA Weekly Petroleum Status Report, Wednesday 10:30 ET, on WTI.

52 releases a year, and the trade is intraday, so it dodges the oil swap that killed #026.

TWO HYPOTHESES, deliberately weighted differently:

  C1  PRE-ANNOUNCEMENT PREMIUM (#037's shape). Hold crude into the 10:30 print, get paid for
      bearing dated uncertainty. **Prior is now POOR and it is stated up front**: this is an
      OWN-EVENT premium, precisely the shape #038a killed — no premium exists ahead of the ECB's or
      the BoJ's own announcements, on 855 events. The one place the shape worked was the FOMC, and
      the migration study says that is because the FOMC prices GLOBAL DOLLAR RISK, which an oil
      inventory statistic does not. Tested honestly, expected to fail.

  C4  POST-ANNOUNCEMENT OVER-REACTION. The print causes a violent jump; does it stick or partly
      reverse? This needs NO consensus/surprise data — it conditions only on the realised jump,
      which is observable at 10:45 — so it is free of the "where do I get analyst forecasts"
      problem that makes most event studies untestable here. A negative jump->after relationship is
      over-reaction (fade it); positive is under-reaction (follow it). Either is tradable; zero is
      an efficient market and the arc closes.

  C0  CALENDAR VALIDATION, and it gates everything. The release dates were DERIVED from the federal
      holiday rule, not scraped. If they are right, |return| in the 10:30-10:35 window is far
      larger on release days than on controls. If that spike is not there, the calendar is wrong
      and no result below means anything.

Controls are Tuesdays and Fridays — NOT Thursdays, which carry the EIA natural-gas storage report
at the same 10:30 clock time.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
CACHE = DATA / "duka_wti_days"
NY = "America/New_York"
BP = 1e4


def load_day(d):
    f = CACHE / f"{pd.Timestamp(d).date()}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    if not len(df):
        return None
    return df[(df.vb > 0) & (df.va > 0)]          # v == 0 is padding, not a quote


def q(df, d, hh, mm, stale=8):
    """mid, half-spread(bp) at or just before hh:mm ET on day d. `d` passed explicitly — Dukascopy
    files are per UTC day, so inferring the date from the first bar is wrong (cost #037 a run)."""
    if df is None or not len(df):
        return None
    t1 = pd.Timestamp(pd.Timestamp(d).date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm)
    w = df[(df.index <= t1) & (df.index >= t1 - pd.Timedelta(minutes=stale))]
    if not len(w):
        return None
    r = w.iloc[-1]
    mid = (r.bid + r.ask) / 2
    return mid, (r.ask - r.bid) / 2 / mid * BP


TIMES = {"t0600": (6, 0), "t0900": (9, 0), "t0930": (9, 30), "t1000": (10, 0),
         "t1029": (10, 29), "t1045": (10, 45), "t1100": (11, 0), "t1200": (12, 0),
         "t1430": (14, 30), "t1600": (16, 0)}


def build(days, tag):
    rows = []
    for d in days:
        df = load_day(d)
        if df is None:
            continue
        rec = {"date": pd.Timestamp(d), "kind": tag}
        ok = True
        for name, (hh, mm) in TIMES.items():
            v = q(df, d, hh, mm)
            if v is None:
                ok = False
                break
            rec[name], rec["h_" + name] = v[0], v[1]
        if ok:
            rows.append(rec)
    return pd.DataFrame(rows)


def ret(t, a, b):
    return (t[b] / t[a] - 1) * BP


def tstat(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


if __name__ == "__main__":
    cal = pd.read_parquet(DATA / "eia_wpsr_calendar.parquet")
    cal = cal[cal.release <= pd.Timestamp.now()]
    clean = pd.DatetimeIndex(cal[~cal.shifted].release)      # 10:30 Wednesdays
    shifted = pd.DatetimeIndex(cal[cal.shifted].release)     # 11:00 Thursdays — different event
    ctl = pd.date_range("2013-01-01", pd.Timestamp.now(), freq="D")
    ctl = pd.DatetimeIndex([d for d in ctl if d.dayofweek in (1, 4)
                            and d not in set(cal.release)])

    ev = build(clean, "release")
    cv = build(ctl, "control")
    print(f"usable days — releases {len(ev)}/{len(clean)}   controls {len(cv)}/{len(ctl)}")
    if not len(ev):
        raise SystemExit("no usable release days — pull incomplete or cache empty")

    print("\n" + "=" * 84)
    print("C0  CALENDAR VALIDATION — is there a volatility spike at 10:30 on the derived dates?")
    print("=" * 84)
    for name, (a, b) in [("10:29->10:45  (the print)", ("t1029", "t1045")),
                         ("10:00->10:29  (just before)", ("t1000", "t1029")),
                         ("11:00->12:00  (an hour after)", ("t1100", "t1200"))]:
        e, c = ret(ev, a, b).abs(), ret(cv, a, b).abs()
        print(f"  mean |move| {name:30s} release {e.mean():7.2f} bp   control {c.mean():7.2f} bp"
              f"   ratio {e.mean() / c.mean():5.2f}x")
    rr = ret(ev, "t1029", "t1045").abs().mean() / ret(cv, "t1029", "t1045").abs().mean()
    print(f"\n  VERDICT: {'CALENDAR CONFIRMED' if rr > 1.5 else 'CALENDAR SUSPECT — STOP'} "
          f"({rr:.2f}x volatility at the print vs controls)")

    print("\n" + "=" * 84)
    print("C1  PRE-ANNOUNCEMENT PREMIUM — hold crude INTO the 10:30 print")
    print("=" * 84)
    print(f"{'window':22s} {'n':>4s} {'release bp':>11s} {'control bp':>11s} {'t(rel)':>7s} {'t(diff)':>8s}")
    for name, a, b in [("06:00 -> 10:29", "t0600", "t1029"),
                       ("09:00 -> 10:29", "t0900", "t1029"),
                       ("09:30 -> 10:29", "t0930", "t1029"),
                       ("10:00 -> 10:29", "t1000", "t1029")]:
        e, c = ret(ev, a, b), ret(cv, a, b)
        print(f"{name:22s} {len(e):>4d} {e.mean():>+11.2f} {c.mean():>+11.2f} "
              f"{tstat(e):>+7.2f} {welch(e, c):>+8.2f}")

    print("\n" + "=" * 84)
    print("C4  OVER-REACTION — does the print's jump stick, or reverse?")
    print("=" * 84)
    jump = ret(ev, "t1029", "t1045")
    for lbl, a, b in [("10:45 -> 11:00", "t1045", "t1100"), ("10:45 -> 12:00", "t1045", "t1200"),
                      ("10:45 -> 14:30", "t1045", "t1430"), ("10:45 -> 16:00", "t1045", "t1600")]:
        after = ret(ev, a, b)
        x = np.column_stack([np.ones(len(jump)), jump.values])
        bta, *_ = np.linalg.lstsq(x, after.values, rcond=None)
        res = after.values - x @ bta
        se = np.sqrt(np.sum(res ** 2) / (len(res) - 2) * np.linalg.inv(x.T @ x)[1, 1])
        # the actual trade: fade the jump, sized by its sign
        fade = -np.sign(jump.values) * after.values
        print(f"  after = a + b*jump, {lbl:15s}  b {bta[1]:+7.4f} (t {bta[1] / se:+5.2f})   "
              f"FADE the jump: {fade.mean():+7.2f} bp/event (t {tstat(fade):+5.2f}, "
              f"hit {float((fade > 0).mean()):.1%})")

    # placebo: the same fade logic on control days at the same clock times
    jc = ret(cv, "t1029", "t1045")
    fc = -np.sign(jc.values) * ret(cv, "t1045", "t1430").values
    print(f"\n  PLACEBO (same clock, no announcement): fade {fc.mean():+7.2f} bp/event "
          f"(t {tstat(fc):+5.2f}, n {len(fc)})")

    print("\n" + "=" * 84)
    print("COST GATE — measured Dukascopy half-spreads on WTI (standing rule: edge >= 5-10x RT)")
    print("=" * 84)
    for t_ in ["t0900", "t1029", "t1045", "t1430"]:
        print(f"  {t_}  median half-spread {ev['h_' + t_].median():.2f} bp")
    rt = ev["h_t1045"].median() + ev["h_t1430"].median()
    print(f"  round trip for a 10:45 -> 14:30 trade: {rt:.2f} bp")
    ev.to_parquet(DATA / "arcC_release_days.parquet")
    cv.to_parquet(DATA / "arcC_control_days.parquet")
    print(f"\n  saved arcC_release_days.parquet ({len(ev)}) / arcC_control_days.parquet ({len(cv)})")
