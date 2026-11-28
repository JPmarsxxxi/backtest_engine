"""Arc A / Step 3c — interrogate the one window that is actually tradable.

K1 located the premium in the EUROPEAN CASH SESSION on FOMC day (09:00-17:30 CET = 03:00-11:30 ET,
ending 2.5 h before the 14:00 ET decision). That window is intraday and crosses no 17:00 ET
rollover, so it is swap-free by construction — unlike #037, which had to dodge the swap with an
18:05 entry.

Questions that decide whether this is a candidate or a curiosity:
  Q1 Does the SESSION window survive the 2011-2015 hole that K2 found in the close-to-close window?
     K2 tested `day`; the tradable window is `sess`, and they need not behave the same.
  Q2 Is it ONE bet or several? GER40/FRA40/EU50/ESP35 are near-identical exposures; and the
     European session overlaps 03:00-09:30 ET with #037's SPY overnight. If the event returns are
     ~1.0 correlated this is a single 8-per-year trade wearing four tickers.
  Q3 Distribution health. 8 events/yr for 27 years is 216 observations — enough to ask whether the
     mean is a mean or two lucky days. Concentration is what killed the standalone case for #037.
  Q4 Is a positive-drift day being confused for an event? Compare against the SAME weekday and
     against non-FOMC Wednesdays, since FOMC announcements are almost always Wednesday.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
START = "1999-01-01"

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))
EUR = ["GER40", "FRA40", "EU50", "ESP35"]


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def sess(label):
    df = px[label].dropna(subset=["open", "close"])
    return ((df.close / df.open - 1) * BP).dropna()


def on(label):
    df = px[label].dropna(subset=["open", "close"])
    return ((df.open / df.close.shift() - 1) * BP).dropna()


print("=" * 94)
print("Q1  SESSION window by era  (ESP35's OPEN is stale 15% of days — shown but not trusted)")
print("=" * 94)
ERAS = [("1999-2010", "1999-01-01", "2010-12-31"), ("2011-2015", "2011-01-01", "2015-12-31"),
        ("2016-2026", "2016-01-01", "2026-12-31"), ("2013-2026", "2013-01-01", "2026-12-31")]
print(f"{'index':7s} | " + " | ".join(f"{e[0]:>21s}" for e in ERAS))
print(f"{'':7s} | " + " | ".join(f"{'n':>3s} {'ev bp':>7s} {'t':>5s} {'%/yr':>5s}" for _ in ERAS))
for label in EUR + ["UK100", "JP225", "US500"]:
    r = on(label) if label == "US500" else sess(label)      # US500 = #037's own window, for scale
    cells = []
    for _, a, b in ERAS:
        s = r[(r.index >= a) & (r.index <= b)]
        f = s.index.isin(FOMC)
        yrs = max((s.index.max() - s.index.min()).days / 365.25, 1e-9)
        cells.append(f"{int(f.sum()):>3d} {s[f].mean():>+7.2f} {welch(s[f], s[~f]):>+5.2f} "
                     f"{s[f].sum() / BP / yrs:>5.1%}" if f.sum() >= 15 else f"{'':>21s}")
    tag = " (on)" if label == "US500" else ""
    print(f"{label + tag:7s} | " + " | ".join(cells))

print("\n" + "=" * 94)
print("Q2  ONE BET OR SEVERAL? correlation of FOMC-day event returns")
print("=" * 94)
legs = {f"{k} sess": sess(k) for k in EUR}
legs["US500 on"] = on("US500")
legs["US500 sess"] = sess("US500")
ev = pd.DataFrame({k: v[v.index.isin(FOMC)] for k, v in legs.items()}).dropna()
print(ev.corr().round(2).to_string())
gc = ev[[f"{k} sess" for k in EUR]].mean(axis=1)
print(f"\n  equal-weight European basket: {gc.mean():+.2f} bp/event  n={len(gc)}  "
      f"t={gc.mean() / (gc.std(ddof=1) / np.sqrt(len(gc))):+.2f}")
print(f"  vs GER40 alone              : {ev['GER40 sess'].mean():+.2f} bp/event  "
      f"t={ev['GER40 sess'].mean() / (ev['GER40 sess'].std(ddof=1) / np.sqrt(len(ev))):+.2f}")
print("  -> a basket that does not beat its best single leg is ONE bet, not four.")

print("\n" + "=" * 94)
print("Q3  DISTRIBUTION HEALTH — GER40 session, FOMC days, 1999+")
print("=" * 94)
g = sess("GER40")
g = g[(g.index >= START)]
h = g[g.index.isin(FOMC)]
srt = h.sort_values()
print(f"  n {len(h)}   mean {h.mean():+.2f} bp   median {h.median():+.2f} bp   "
      f"sd {h.std():.1f}   hit {float((h > 0).mean()):.1%}")
print(f"  skew {h.skew():+.2f}   worst {srt.iloc[0]:+.0f} bp ({srt.index[0].date()})   "
      f"best {srt.iloc[-1]:+.0f} bp ({srt.index[-1].date()})")
tot = h.sum()
for k in (1, 3, 5, 10):
    print(f"  top {k:>2d} events carry {srt.iloc[-k:].sum() / tot:6.1%} of the total")
print(f"  mean excluding best AND worst event: {h.drop([srt.index[0], srt.index[-1]]).mean():+.2f} bp")
print(f"  median-based estimate (outlier-proof): {h.median():+.2f} bp")
yr = h.groupby(h.index.year).sum() / BP
print(f"  positive years {int((yr > 0).sum())}/{len(yr)}   worst year {yr.min():+.2%} "
      f"({yr.idxmin()})   best {yr.max():+.2%} ({yr.idxmax()})")

print("\n" + "=" * 94)
print("Q4  IS IT THE EVENT OR THE WEEKDAY? FOMC announces on a Wednesday")
print("=" * 94)
print(f"  FOMC dates that are Wednesday: {float((FOMC.dayofweek == 2).mean()):.1%}")
for label in ["GER40", "FRA40", "EU50"]:
    r = sess(label)
    r = r[r.index >= START]
    f = r.index.isin(FOMC)
    wed = (r.index.dayofweek == 2)
    print(f"  {label:6s}  FOMC {r[f].mean():+7.2f} | non-FOMC Wed {r[wed & ~f].mean():+7.2f} "
          f"| all non-FOMC {r[~f].mean():+7.2f} | t(FOMC vs non-FOMC Wed) "
          f"{welch(r[f], r[wed & ~f]):+5.2f}")
