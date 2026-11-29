"""Arc C / Step 4 — the refinement pass owed to a kill, before killing.

Step 3 on 565 validated release days found:
  C1 pre-announcement premium: -0.17 bp, t=-0.06. Nothing (as #038a predicted for own-event premia).
  C4 fade-the-jump: negative at every horizon AND negative on placebo days too.

Note the fade sign: fade = -sign(jump) x after, so FOLLOWING the jump is the mirror image and IS
positive (+8.82 bp to 12:00, t=+2.12). But the placebo follows for +5.11 too, so most of it is
ordinary intraday momentum, not an announcement effect. Before killing, three refinements that
could plausibly rescue it — each one a lever a real effect would respond to:

  R1 SIZE. Momentum/reversal after news is usually concentrated in LARGE surprises. Condition on
     the jump's size quintile and net off the placebo at the same quintile.
  R2 POSITIONING. Does the direction of the pre-print drift predict the post-print move? If traders
     flatten into 10:30 and re-establish after, the pre-drift should reverse.
  R3 ERA. 2013-2019 vs 2020-2026.

Cost reality throughout: measured Dukascopy WTI round trip is 7.76 bp. FTMO measured 3-7x tighter
than Dukascopy on US500 (#029f/g), so the optimistic FTMO round trip is ~1.1-2.6 bp. The standing
rule (edge >= 5-10x round trip) therefore needs 5.5-26 bp of NET-OF-PLACEBO edge to survive.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r"C:\Users\User\backtest_engine\backtest_engine2\data")
BP = 1e4
ev = pd.read_parquet(DATA / "arcC_release_days.parquet")
cv = pd.read_parquet(DATA / "arcC_control_days.parquet")


def ret(t, a, b):
    return (t[b] / t[a] - 1) * BP


def tstat(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


for t in (ev, cv):
    t["jump"] = ret(t, "t1029", "t1045")
    t["after12"] = ret(t, "t1045", "t1200")
    t["after1430"] = ret(t, "t1045", "t1430")
    t["pre"] = ret(t, "t0900", "t1029")

print("=" * 90)
print("R1  SIZE — follow-the-jump by jump-size quintile, NET of the placebo at the same quintile")
print("=" * 90)
qs = pd.qcut(ev.jump.abs(), 5, labels=False)
qc = pd.qcut(cv.jump.abs(), 5, labels=False)
print(f"{'quintile':>9s} {'n':>4s} {'|jump| bp':>10s} | {'follow->12:00':>20s} | "
      f"{'placebo':>14s} | {'NET':>8s}")
for k in range(5):
    e = ev[qs == k]
    c = cv[qc == k]
    fe = np.sign(e.jump) * e.after12
    fc = np.sign(c.jump) * c.after12
    print(f"{k + 1:>9d} {len(e):>4d} {e.jump.abs().mean():>10.1f} | "
          f"{fe.mean():>+9.2f} bp (t{tstat(fe):>+5.2f}) | {fc.mean():>+8.2f} bp | "
          f"{fe.mean() - fc.mean():>+7.2f}")

print("\n" + "=" * 90)
print("R2  POSITIONING — does the pre-print drift predict the post-print move?")
print("=" * 90)
for lbl, col in [("jump 10:29->10:45", "jump"), ("after 10:45->12:00", "after12"),
                 ("after 10:45->14:30", "after1430")]:
    x = np.column_stack([np.ones(len(ev)), ev.pre.values])
    b, *_ = np.linalg.lstsq(x, ev[col].values, rcond=None)
    r = ev[col].values - x @ b
    se = np.sqrt(np.sum(r ** 2) / (len(r) - 2) * np.linalg.inv(x.T @ x)[1, 1])
    xc = np.column_stack([np.ones(len(cv)), cv.pre.values])
    bc, *_ = np.linalg.lstsq(xc, cv[col].values, rcond=None)
    print(f"  {lbl:20s} on pre-drift:  b {b[1]:+7.4f} (t {b[1] / se:+5.2f})   "
          f"placebo b {bc[1]:+7.4f}")

print("\n" + "=" * 90)
print("R3  ERA")
print("=" * 90)
for a, b_ in [("2013-01-01", "2019-12-31"), ("2020-01-01", "2026-12-31")]:
    e = ev[(ev.date >= a) & (ev.date <= b_)]
    c = cv[(cv.date >= a) & (cv.date <= b_)]
    fe = np.sign(e.jump) * e.after12
    fc = np.sign(c.jump) * c.after12
    pre = ret(e, "t0900", "t1029")
    print(f"  {a[:4]}-{b_[:4]}  n {len(e):>3d}   pre-premium {pre.mean():+6.2f} bp (t{tstat(pre):+5.2f})"
          f"   follow->12:00 {fe.mean():+6.2f} (t{tstat(fe):+5.2f})   placebo {fc.mean():+6.2f}"
          f"   NET {fe.mean() - fc.mean():+6.2f}")

print("\n" + "=" * 90)
print("VERDICT vs the standing cost rule")
print("=" * 90)
best = max((np.sign(ev[qs == k].jump) * ev[qs == k].after12).mean()
           - (np.sign(cv[qc == k].jump) * cv[qc == k].after12).mean() for k in range(5))
print(f"  best net-of-placebo edge found anywhere above: {best:+.2f} bp")
for name, rt in [("Dukascopy measured", 7.76), ("FTMO optimistic (7x tighter)", 1.11),
                 ("FTMO conservative (3x tighter)", 2.59)]:
    print(f"  vs {name:32s} round trip {rt:5.2f} bp  ->  {best / rt:5.1f}x  "
          f"{'PASS' if best / rt >= 5 else 'FAIL (rule needs >=5x)'}")
