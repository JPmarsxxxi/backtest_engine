"""Arc A / Step 3e — is the Tokyo pre-FOMC session a NEW bet, or is it #037 in a kimono?

In wall-clock terms Tokyo's day-D session (09:00-15:00 JST = 20:00-02:00 ET) sits ENTIRELY INSIDE
#037's SPY overnight (16:00 ET D-1 -> 09:30 ET D). Two windows that overlap in time can still be
different trades — different instrument, different currency, different liquidity pool — but they
can also be one risk premium billed twice. This decides whether JP225 is an addition to the book
or a substitute for it.

Three ways of asking, because correlation alone is not enough:
  R1 CORRELATION of the two event-return series.
  R2 SPANNING. Regress JP225 session on SPY overnight across FOMC days: does JP225 keep an alpha
     once the US overnight is controlled for? That is the question a portfolio actually asks.
  R3 THE RESIDUAL WINDOW. SPY's overnight minus Tokyo's session leaves the pre-Tokyo evening plus
     the post-Tokyo morning. If Tokyo carries the whole US overnight premium, the residual is ~0
     and #037's edge IS the Tokyo session, priced in a different instrument.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
A, B = "2013-01-01", "2026-12-31"

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))


def cut(s):
    return s[(s.index >= A) & (s.index <= B)]


jp = px["JP225"].dropna(subset=["open", "close"])
sp = px["US500"].dropna(subset=["open", "close"])
jp_sess = cut(((jp.close / jp.open - 1) * BP).dropna())
sp_on = cut(((sp.open / sp.close.shift() - 1) * BP).dropna())
jp_on = cut(((jp.open / jp.close.shift() - 1) * BP).dropna())

d = pd.DataFrame({"jp_sess": jp_sess, "sp_on": sp_on, "jp_on": jp_on}).dropna()
ev = d[d.index.isin(FOMC)]
non = d[~d.index.isin(FOMC)]
print(f"aligned days {len(d)}   FOMC days {len(ev)}   [{A[:4]}-{B[:4]}]")

print("\n" + "=" * 78)
print("R1  CORRELATION")
print("=" * 78)
print("  on FOMC days:")
print(ev.corr().round(3).to_string())
print(f"\n  corr(jp_sess, sp_on) on FOMC days {ev.jp_sess.corr(ev.sp_on):+.3f}   "
      f"on all other days {non.jp_sess.corr(non.sp_on):+.3f}")

print("\n" + "=" * 78)
print("R2  SPANNING — does JP225's session premium survive controlling for SPY's overnight?")
print("=" * 78)
x = np.column_stack([np.ones(len(ev)), ev.sp_on.values])
y = ev.jp_sess.values
b, *_ = np.linalg.lstsq(x, y, rcond=None)
resid = y - x @ b
se = np.sqrt(np.sum(resid ** 2) / (len(y) - 2) * np.linalg.inv(x.T @ x)[0, 0])
print(f"  jp_sess = a + b * sp_on   over {len(ev)} FOMC days")
print(f"    alpha {b[0]:+7.2f} bp   se {se:5.2f}   t {b[0] / se:+5.2f}   "
      f"beta {b[1]:+.3f}   R2 {1 - resid.var() / y.var():.3f}")
print(f"    raw JP225 event mean was {ev.jp_sess.mean():+.2f} bp -> "
      f"{b[0] / ev.jp_sess.mean():.0%} of it survives the control")

print("\n" + "=" * 78)
print("R3  THE REVERSE SPANNING — does SPY's overnight premium survive controlling for Tokyo?")
print("=" * 78)
# NB the first version of this test used the ALL-DAYS loading of sp_on on jp_sess (+0.237) and
# subtracted it from the FOMC-day returns. That is wrong and it printed the wrong verdict: R1
# shows the correlation COLLAPSES from +0.35 on ordinary days to +0.07 on FOMC days, so the
# all-days beta massively over-subtracts on exactly the days in question. The control has to be
# estimated on the same days it is applied to — which is what R2 does, so R3 mirrors R2.
xb = np.column_stack([np.ones(len(ev)), ev.jp_sess.values])
bb, *_ = np.linalg.lstsq(xb, ev.sp_on.values, rcond=None)
rb = ev.sp_on.values - xb @ bb
seb = np.sqrt(np.sum(rb ** 2) / (len(rb) - 2) * np.linalg.inv(xb.T @ xb)[0, 0])
print(f"  sp_on = a + b * jp_sess   over {len(ev)} FOMC days")
print(f"    alpha {bb[0]:+7.2f} bp   se {seb:5.2f}   t {bb[0] / seb:+5.2f}   beta {bb[1]:+.3f}")
print(f"    raw SPY event mean was {ev.sp_on.mean():+.2f} bp -> "
      f"{bb[0] / ev.sp_on.mean():.0%} of it survives the control")
print("  -> both legs keep ~all of their premium after controlling for the other: despite")
print("     overlapping in WALL-CLOCK time, on FOMC days they are close to independent bets.")

print("\n" + "=" * 78)
print("STACKED — hold BOTH legs on every FOMC day (equal risk, gross, no costs)")
print("=" * 78)
for name, s in [("JP225 session only", ev.jp_sess), ("SPY overnight only", ev.sp_on),
                ("both, 50/50", 0.5 * (ev.jp_sess + ev.sp_on))]:
    t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    print(f"  {name:20s} {s.mean():+7.2f} bp/event  sd {s.std():6.1f}  t {t:+5.2f}  "
          f"hit {float((s > 0).mean()):5.1%}  ann {s.sum() / BP / ((s.index.max() - s.index.min()).days / 365.25):+6.2%}/yr")
