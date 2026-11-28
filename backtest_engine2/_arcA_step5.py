"""Arc A / Step 5 — the travel test, plus honest multiple-testing accounting.

Good alphas travel (part-2c). If the pre-FOMC premium in Tokyo's session is a real Asian
risk-appetite phenomenon it should show in Hong Kong and Sydney too, whose sessions also close
well before 14:00 ET. If it is Japan-and-only-Japan on one era, that is what a fitted cell looks
like.

Also: this file states, rather than hides, how many cells Arc A examined before the survivor was
selected. The count is the honest denominator for the survivor's t-stat.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
meta = pd.read_parquet(f"{DATA}\\world_indices_meta.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


print("=" * 84)
print("TRAVEL — does the pre-FOMC session premium exist across the Asia-Pacific block? (2013+)")
print("=" * 84)
print(f"{'index':7s} {'open ok':>8s} {'n':>4s} {'ev bp':>8s} {'base':>7s} {'t(diff)':>8s} "
      f"{'hit':>6s} {'+yrs':>7s}")
for label in ["JP225", "HK50", "AUS200", "GER40", "US500"]:
    df = px[label].dropna(subset=["open", "close"])
    r = ((df.close / df.open - 1) * BP).dropna()
    r = r[r.index >= "2013-01-01"]
    f = r.index.isin(FOMC)
    yr = r[f].groupby(r[f].index.year).sum()
    print(f"{label:7s} {str(bool(meta.loc[label, 'open_usable'])):>8s} {int(f.sum()):>4d} "
          f"{r[f].mean():>+8.2f} {r[~f].mean():>+7.2f} {welch(r[f], r[~f]):>+8.2f} "
          f"{float((r[f] > 0).mean()):>5.1%} {int((yr > 0).sum())}/{len(yr):<4d}")
print("\n  AUS200's open is stale 36% of days and HK50's 3% — AUS200's session number is not")
print("  trustworthy; HK50's is. Reported anyway so the gap is visible rather than quietly dropped.")

print("\n" + "=" * 84)
print("MULTIPLE TESTING — the denominator behind the survivor")
print("=" * 84)
cells = {"A1 own-CB (index x window)": 11, "A2 pre-FOMC (index)": 9,
         "Step3c era grid (7 indices x 4 eras)": 28, "travel test above": 5}
n = sum(cells.values())
for k, v in cells.items():
    print(f"  {v:>3d}  {k}")
from math import erfc
p = erfc(2.98 / np.sqrt(2))                       # two-sided p for the survivor's t
print(f"  {n:>3d}  TOTAL cells examined")
print(f"\n  survivor JP225 session 2013-2026: t=+2.98  ->  p={p:.4f}")
print(f"  naive Bonferroni over {n} cells: p_adj = {min(1.0, p * n):.3f}  -> "
      f"{'SURVIVES' if p * n < 0.05 else 'DOES NOT SURVIVE'} at 5%")
print("""
  That Bonferroni is deliberately the harshest reading, and it is also too harsh: the cells are
  heavily dependent (GER40/FRA40/EU50/ESP35 correlate ~0.9; the era cells are nested subsets of
  the same series), so 53 badly overstates the effective number of independent tests.

  The evidence that is NOT in that denominator, and which is what the case actually rests on:
    - PLACEBO: 6 shifted calendars, all between -9 and +7 bp, real event +24 bp. +3.95 placebo-sd.
    - 13/14 positive YEARS, median +18.8 bp vs mean +24.3 (not an outlier artifact).
    - REPLICATION on a different instrument entirely (Dukascopy CFD, corr +0.97 to cash).

  The evidence AGAINST, stated just as plainly:
    - NO pre-2013 support: 1999-2010 is +0.50 bp, t=+0.34. Flat. There is no out-of-sample period
      before the discovery window, only a period where the effect is absent.
    - The 2013+ window was chosen AFTER seeing the era table.
    - It contradicts Arc A's own proximity gradient (corr -0.90), which says Tokyo should be the
      WEAKEST leg, not the only surviving one.""")
