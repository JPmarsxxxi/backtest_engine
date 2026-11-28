"""Arc C — the honest headline, replacing the cherry-picked one.

_arcC_step4.py printed "best net-of-placebo edge found anywhere: +19.33 bp" and then graded THAT
against the cost rule. That is the MAXIMUM over five jump-size buckets — a selected extreme, not an
edge, and grading it is exactly the error the whole log exists to prevent. This file computes the
one number a trader would actually earn: follow the jump on EVERY release, no bucket selection.

It also confronts the reason to distrust R1: the size gradient is INCOHERENT. Follow-through by
jump-size quintile came out +17.2 / +4.6 / +19.3 / +6.8 / -8.8 bp. A real post-news momentum effect
is monotone in surprise size. Quintile 1 — jumps averaging 8.7 bp — cannot generate 19.7 bp of
continuation; that is noise with two lucky buckets out of five.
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
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


print("=" * 92)
print("THE HONEST HEADLINE — follow the jump on EVERY release, no bucket selection")
print("=" * 92)
print(f"{'exit':>8s} | {'release: bp/event':>26s} | {'placebo: bp/event':>26s} | {'NET':>8s} {'t(diff)':>8s}")
rows = {}
for lbl, col_a, col_b in [("11:00", "t1045", "t1100"), ("12:00", "t1045", "t1200"),
                          ("14:30", "t1045", "t1430"), ("16:00", "t1045", "t1600")]:
    fe = (np.sign(ev.jump if "jump" in ev else ret(ev, "t1029", "t1045"))
          * ret(ev, col_a, col_b))
    fc = (np.sign(ret(cv, "t1029", "t1045")) * ret(cv, col_a, col_b))
    rows[lbl] = (fe, fc)
    print(f"{lbl:>8s} | {fe.mean():>+11.2f} (t{tstat(fe):>+5.2f}, n{len(fe):>4d}) | "
          f"{fc.mean():>+11.2f} (t{tstat(fc):>+5.2f}, n{len(fc):>4d}) | "
          f"{fe.mean() - fc.mean():>+7.2f} {welch(fe, fc):>+8.2f}")

fe, fc = rows["12:00"]
net = fe.mean() - fc.mean()
print(f"""
The best-behaved cell is the 12:00 exit: {fe.mean():+.2f} bp on releases vs {fc.mean():+.2f} on placebo days,
NET {net:+.2f} bp, Welch t {welch(fe, fc):+.2f}. Not significant. And it is one of four horizons tried.""")

print("\n" + "=" * 92)
print("COST GATE on the honest number (standing rule: edge >= 5-10x round trip)")
print("=" * 92)
rt_duka = ev.h_t1045.median() + ev.h_t1200.median() if "h_t1200" in ev else ev.h_t1045.median() * 2
for name, rt in [("Dukascopy MEASURED", rt_duka),
                 ("FTMO conservative (3x tighter)", rt_duka / 3),
                 ("FTMO optimistic (7x tighter)", rt_duka / 7)]:
    x = net / rt
    print(f"  {name:32s} round trip {rt:5.2f} bp   edge/cost {x:5.1f}x   "
          f"{'PASS' if x >= 5 else 'FAIL'}")
print(f"""
  Even taking the FTMO-optimistic spread and ignoring that the edge is not statistically
  significant, this is {net / (rt_duka / 7):.1f}x on ~52 trades/yr = {net / 1e4 * 52:.2%}/yr gross of slippage at 1x.""")

print("\n" + "=" * 92)
print("ARC C VERDICT")
print("=" * 92)
pre = ret(ev, "t0900", "t1029")
print(f"  C1 pre-announcement premium  {pre.mean():+6.2f} bp (t {tstat(pre):+5.2f}, n {len(pre)})  -> DEAD")
print(f"  C4 post-print follow-through {net:+6.2f} bp net of placebo (t {welch(*rows['12:00']):+5.2f})  "
      f"-> not significant, size-incoherent, sub-economic")
print("  C0 calendar validated at 2.11x print-window volatility, so these are real release dates")
print("     and this is a well-powered NEGATIVE, not a data failure.")
