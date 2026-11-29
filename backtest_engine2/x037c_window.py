"""x037c — STEP 5 (cont.): are we measuring the same thing the literature says DIED?

Step 5 found FOMC-eve overnight returns STRONGEST post-2015 (+16.3bp, t 2.80), which contradicts
Kurov, Wolfe & Gilbert's finding that pre-FOMC drift died after 2015 — and this program already files
that death as a case study. Before trusting our number we must check we are measuring the same window.

  Lucca & Moench (JF 2015) measure the ~24 HOURS BEFORE the 14:00 ET announcement:
      14:00 (T-1)  ->  14:00 (T)
  We measure only the OVERNIGHT SLICE inside it:
      close (T-1)  ->  open (T)          (live: 18:05 -> 09:30)

If the drift died in the day-session pieces while surviving overnight, both results are true and ours
is a genuinely different (and still tradeable) quantity. If our slice is just the same effect measured
noisily, the contradiction is ours to explain away and the signal is weaker than it looks.

TWO DECOMPOSITIONS:
  A. DAILY (SPY 1994-2026, full history): prior-day session | overnight | announcement-day session.
  B. INTRADAY (US500 1-min, 2019-2026 — the disputed era): the actual Lucca-Moench clock,
     14:00(T-1)->16:00(T-1) | 16:00(T-1)->09:30(T) | 09:30(T)->14:00(T) | 14:00(T)->16:00(T).
"""
import numpy as np
import pandas as pd
import overnight_rf_features as orf
from scipy import stats

NY = "America/New_York"


def line(label, r, base=None):
    if len(r) < 10:
        print(f"    {label:<34} n={len(r)} — too few")
        return
    t = f"{stats.ttest_ind(r, base, equal_var=False).statistic:+5.2f}" if base is not None else "    -"
    print(f"    {label:<34} n={len(r):<4} mean {r.mean():+7.2f} bp  hit {(r > 0).mean():5.1%}  t {t}")


if __name__ == "__main__":
    cal = pd.read_parquet("data/macro_event_calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    fomc = set(cal.loc[cal.event == "FOMC", "date"])

    # ---------- A. daily decomposition, full history ----------
    px = orf.yahoo_ohlc("SPY")
    d = pd.DataFrame({
        "prev_sess": (px.close / px.open - 1).shift(1) * 1e4,   # session of T-1
        "overnight": (px.open / px.close.shift(1) - 1) * 1e4,   # close(T-1) -> open(T)   <- OURS
        "ann_sess": (px.close / px.open - 1) * 1e4,             # open(T) -> close(T), spans 14:00
    }, index=px.index).dropna()
    d = d[d.overnight != 0]
    is_ann = d.index.isin(fomc)

    print("=" * 82)
    print("A. DAILY DECOMPOSITION (SPY) — rows are FOMC ANNOUNCEMENT days (T); t vs non-FOMC days")
    for era, sl in (("1994-2014", d.index < "2015-01-01"), ("2015-2026", d.index >= "2015-01-01")):
        print(f"  {era}:")
        for col in ("prev_sess", "overnight", "ann_sess"):
            line(col, d.loc[sl & is_ann, col], d.loc[sl & ~is_ann, col])

    # ---------- B. intraday, the real Lucca-Moench clock ----------
    raw = pd.read_parquet("data/us500_1m.parquet")
    ts = pd.to_datetime(raw["open_time"], utc=True).dt.tz_convert(NY)
    s = pd.Series(raw["close"].values, index=ts).sort_index()
    s = s[~s.index.duplicated()]

    def at(day, hh, mm):
        """last print at or before hh:mm NY on `day` (within 30min lookback)."""
        t1 = pd.Timestamp(day.date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm)
        w = s.loc[t1 - pd.Timedelta(minutes=30):t1]
        return w.iloc[-1] if len(w) else np.nan

    days = sorted(set(s.index.normalize()))
    dayset = {pd.Timestamp(x.date()): x for x in days}
    rows = []
    for x in sorted(dayset):
        prev = [p for p in sorted(dayset) if p < x]
        if not prev:
            continue
        p = prev[-1]
        a, b = dayset[p], dayset[x]
        v = {"date": x, "is_fomc": x in fomc}
        px1400p, px1600p = at(a, 14, 0), at(a, 16, 0)
        px0930, px1400, px1600 = at(b, 9, 30), at(b, 14, 0), at(b, 16, 0)
        v["pm_before"] = (px1600p / px1400p - 1) * 1e4
        v["overnight"] = (px0930 / px1600p - 1) * 1e4
        v["morning"] = (px1400 / px0930 - 1) * 1e4
        v["reaction"] = (px1600 / px1400 - 1) * 1e4
        v["LM_24h"] = (px1400 / px1400p - 1) * 1e4
        rows.append(v)
    f = pd.DataFrame(rows).set_index("date").dropna()

    print("=" * 82)
    print(f"B. INTRADAY DECOMPOSITION (US500 1-min, {f.index.min().date()} -> {f.index.max().date()})")
    print(f"   FOMC announcement days in sample: {int(f.is_fomc.sum())}")
    for col, desc in (("pm_before", "14:00->16:00 day T-1"),
                      ("overnight", "16:00(T-1)->09:30(T)  <- OURS"),
                      ("morning", "09:30->14:00 day T"),
                      ("reaction", "14:00->16:00 day T (the news)"),
                      ("LM_24h", "LUCCA-MOENCH 24h total")):
        line(desc, f.loc[f.is_fomc, col], f.loc[~f.is_fomc, col])

    print("\n   share of the Lucca-Moench 24h window earned in each piece (FOMC days):")
    g = f[f.is_fomc]
    tot = g.LM_24h.mean()
    for col, desc in (("pm_before", "14:00->16:00 T-1"), ("overnight", "overnight  <- OURS"),
                      ("morning", "09:30->14:00 T")):
        print(f"     {desc:<24} {g[col].mean():+7.2f} bp = {g[col].mean() / tot:6.0%} of the 24h window")
    print(f"     {'TOTAL 24h':<24} {tot:+7.2f} bp")
