"""Arc A / Step 3d — the one surviving cell, treated as a suspect rather than a discovery.

Q1 left exactly one new positive: JP225's Tokyo session on FOMC day, +24.3 bp t=+2.98 over
2013-2026, growing across eras (+0.5 -> +8.6 -> +19.2). Everything else European is dead modern.

Reasons to distrust it BEFORE testing it — stated first so the tests are not read charitably:
  (a) MULTIPLE TESTING. Arc A has now examined ~8 indices x 3 windows x 4 eras. Under the null,
      ~96 cells produce a |t|>2.9 about 0.3 times by chance. One survivor is roughly what noise
      looks like.
  (b) IT CONTRADICTS ITS OWN MECHANISM. K3's proximity gradient (corr -0.90) says the premium
      should be LARGEST nearest the 14:00 ET decision. Tokyo closes 12 h before — the far end. The
      one cell that survived is the one the story predicts should be weakest.
  (c) IT ONLY APPEARS LATE. A premium absent for its first 14 years and present for its last 13 is
      the profile of a regime, or of a fit.

So: three tests it must pass, all of them things a real effect passes and a fitted one does not.
  P1 PLACEBO DATES. Shift the whole FOMC calendar by +-1..3 weeks (same weekday, same seasonality,
     no announcement). A real event premium vanishes on placebo dates. If the placebos are as big,
     the "premium" is just Tokyo's unconditional behaviour on those weekdays.
  P2 HALF-SPLIT of the surviving window itself. 2013-2019 vs 2020-2026.
  P3 CONCENTRATION. Does it survive removing its best few days, and is the median positive?
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def sess(label, a="2013-01-01", b="2026-12-31"):
    df = px[label].dropna(subset=["open", "close"])
    r = ((df.close / df.open - 1) * BP).dropna()
    return r[(r.index >= a) & (r.index <= b)]


print("=" * 88)
print("P1  PLACEBO DATES — same weekday, no announcement. JP225 Tokyo session, 2013-2026")
print("=" * 88)
r = sess("JP225")
print(f"{'shift':>10s} {'n':>4s} {'mean bp':>9s} {'t(diff)':>8s}")
for wk in (-3, -2, -1, 0, 1, 2, 3):
    d = FOMC + pd.Timedelta(weeks=wk)
    f = r.index.isin(d)
    if f.sum() < 15:
        continue
    tag = "REAL FOMC" if wk == 0 else f"{wk:+d} weeks"
    print(f"{tag:>10s} {int(f.sum()):>4d} {r[f].mean():>+9.2f} {welch(r[f], r[~f]):>+8.2f}"
          + ("   <-- the event" if wk == 0 else ""))
pl = []
for wk in (-3, -2, -1, 1, 2, 3):
    d = FOMC + pd.Timedelta(weeks=wk)
    f = r.index.isin(d)
    if f.sum() >= 15:
        pl.append(r[f].mean())
print(f"\n  placebo mean of means {np.mean(pl):+.2f} bp   (sd across placebos {np.std(pl):.2f})")
print(f"  real event            {r[r.index.isin(FOMC)].mean():+.2f} bp")
z = (r[r.index.isin(FOMC)].mean() - np.mean(pl)) / (np.std(pl, ddof=1) + 1e-12)
print(f"  event vs placebo spread = {z:+.2f} placebo-sd  "
      f"({'SEPARATES' if abs(z) > 2 else 'DOES NOT SEPARATE'} from placebo)")

print("\n" + "=" * 88)
print("P2  HALF-SPLIT of the surviving window")
print("=" * 88)
for label in ["JP225", "EU50", "US500"]:
    for a, b in (("2013-01-01", "2019-12-31"), ("2020-01-01", "2026-12-31")):
        if label == "US500":
            df = px[label].dropna(subset=["open", "close"])
            rr = ((df.open / df.close.shift() - 1) * BP).dropna()
            rr = rr[(rr.index >= a) & (rr.index <= b)]
            win = "on"
        else:
            rr, win = sess(label, a, b), "sess"
        f = rr.index.isin(FOMC)
        print(f"  {label:6s} {win:5s} {a[:4]}-{b[:4]}  n {int(f.sum()):>3d}  "
              f"{rr[f].mean():>+8.2f} bp  t(diff) {welch(rr[f], rr[~f]):>+5.2f}")

print("\n" + "=" * 88)
print("P3  CONCENTRATION — JP225 session, FOMC days, 2013-2026")
print("=" * 88)
h = sess("JP225")[sess("JP225").index.isin(FOMC)]
s = h.sort_values()
print(f"  n {len(h)}   mean {h.mean():+.2f}   median {h.median():+.2f}   hit {float((h > 0).mean()):.1%}"
      f"   skew {h.skew():+.2f}")
for k in (1, 3, 5):
    print(f"  drop top {k}: mean {s.iloc[:-k].mean():+7.2f} bp   "
          f"(top {k} carry {s.iloc[-k:].sum() / h.sum():5.1%})")
yr = h.groupby(h.index.year).sum() / BP
print(f"  positive years {int((yr > 0).sum())}/{len(yr)}    by year: "
      + " ".join(f"{y}:{v:+.1%}" for y, v in yr.items()))
