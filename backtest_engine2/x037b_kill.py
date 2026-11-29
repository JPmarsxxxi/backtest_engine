"""x037b — STEP 5: try to KILL the FOMC-eve overnight signal.

Step 3 found: FOMC-eve nights +13.52bp gross vs +2.68 baseline, hit 65.2%, t +2.82, n=256 (1994-2026).
Step 5 is the gauntlet. Four tests, all pre-committed here BEFORE running:

  1. DECAY-FIRST (the dominant one). Lucca & Moench (JF 2015) documented pre-FOMC drift; Kurov, Wolfe
     & Gilbert reported it dead post-2015, and this program already files it as a decayed case study.
     Split 1994-2011 / 2011-2015 / 2015-2026. KILL if the post-2015 block is ~0 or negative.
  2. TRAVELS? A real effect is macro-wide, not SPY-specific. Re-run on QQQ / DIA / IWM (US) and EWJ /
     EFA (non-US, where an FOMC drift should be weaker but present via global risk appetite).
  3. NEIGHBOUR PROFILE. Zero parameters means nothing to sweep, so the sensitivity analogue is the
     event-time profile: mean overnight return on nights T-3..T+3 around the announcement. A real dated
     premium should peak on the eve and fade; an isolated spike with noise either side is luck-shaped.
  4. DISTRIBUTION HEALTH. Is the mean an artifact of a few nights? median, 10% trimmed mean, and the
     share of the total contributed by the best 5 nights.

No refinement anywhere in this file — we are trying to break it, not improve it.
"""
import numpy as np
import pandas as pd
import overnight_rf_features as orf
from scipy import stats

COST_BP = 0.80


def overnight(sym):
    px = orf.yahoo_ohlc(sym)
    on = (px.open.shift(-1) / px.close - 1) * 1e4
    on = on[(on != 0) & on.notna()]
    return on


def block(r, other, label):
    if len(r) < 15:
        print(f"    {label:<14} n={len(r):<4} — too few")
        return
    t = stats.ttest_ind(r, other, equal_var=False).statistic
    print(f"    {label:<14} n={len(r):<4} mean {r.mean():+7.2f}  vs other {other.mean():+6.2f}  "
          f"hit {(r > 0).mean():5.1%}  t {t:+5.2f}")


if __name__ == "__main__":
    cal = pd.read_parquet("data/macro_event_calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    fomc = sorted(set(cal.loc[cal.event == "FOMC", "date"]))

    def flag_eve(idx):
        nxt = pd.Series(idx, index=idx).shift(-1)
        return nxt.isin(fomc).values, nxt.notna().values

    on = overnight("SPY")
    eve, have = flag_eve(on.index)
    on, eve = on[have], eve[have]

    print("=" * 78)
    print("TEST 1 — DECAY-FIRST (SPY)")
    for lbl, sl in (("1994-2010", on.index < "2011-01-01"),
                    ("2011-2014", (on.index >= "2011-01-01") & (on.index < "2015-01-01")),
                    ("2015-2026", on.index >= "2015-01-01")):
        block(on[sl][eve[sl]], on[sl][~eve[sl]], lbl)

    print("=" * 78)
    print("TEST 2 — DOES IT TRAVEL? (same rule, other indices; full available history)")
    for sym, name in (("QQQ", "Nasdaq"), ("DIA", "Dow"), ("IWM", "Russell2k"),
                      ("EFA", "IntlDev"), ("EWJ", "Japan")):
        try:
            o = overnight(sym)
            e, h = flag_eve(o.index)
            o, e = o[h], e[h]
            print(f"  {name:<10} ({o.index.min().year}+)", end="")
            block(o[e], o[~e], "FOMC-eve")
            post = o.index >= "2015-01-01"
            block(o[post][e[post]], o[post][~e[post]], "  post-2015")
        except Exception as ex:
            print(f"  {name}: FAILED {type(ex).__name__} {str(ex)[:60]}")

    print("=" * 78)
    print("TEST 3 — EVENT-TIME PROFILE (SPY, mean overnight bp by night relative to announcement)")
    pos = {d: i for i, d in enumerate(on.index)}
    rel = pd.Series(np.nan, index=on.index)
    idx = list(on.index)
    for d in fomc:
        if d not in pos:
            continue
        k = pos[d]
        for off in range(-3, 4):
            j = k + off
            if 0 <= j < len(idx):
                rel.iloc[j] = off
    for off in range(-3, 4):
        r = on[rel == off]
        tag = " <- the eve (night T-1 -> open T)" if off == -1 else ""
        if len(r):
            print(f"    T{off:+d}  n={len(r):<4} mean {r.mean():+7.2f}  hit {(r > 0).mean():5.1%}{tag}")

    print("=" * 78)
    print("TEST 4 — DISTRIBUTION HEALTH (SPY FOMC-eve)")
    r = on[eve]
    trimmed = stats.trim_mean(r, 0.10)
    top5 = r.nlargest(5).sum()
    print(f"    mean {r.mean():+.2f}   median {r.median():+.2f}   10%-trimmed {trimmed:+.2f}")
    print(f"    best 5 nights contribute {top5:+.0f} of {r.sum():+.0f} bp total = {top5 / r.sum():.0%}")
    print(f"    mean excluding best 5: {r.nsmallest(len(r) - 5).mean():+.2f} bp")
    print(f"    net of {COST_BP}bp cost, post-2015 only: "
          f"{on[on.index >= '2015-01-01'][eve[on.index >= '2015-01-01']].mean() - COST_BP:+.2f} bp")
