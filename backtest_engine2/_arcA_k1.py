"""Is the US pre-FOMC window really WIDENING backwards, or is k=1 just noise?

H1 turned up the one thing that looks like genuine migration: for US500's overnight window, the
night TWO sessions before the announcement went from -0.04 bp (1999-2010) to +10.75 bp, t=+1.93
(2013-2026). That is the front-running signature — as a trade becomes known, the compensation is
earned earlier.

But k=4 came in at t=+2.25 with no story at all, which is a direct readout of how much noise lives
in this grid: I looked at 5 lags x 4 series = 20 cells. So k=1 needs the same placebo treatment
that made the Tokyo result credible, not a charitable reading.

Placebo: shift the whole FOMC calendar by +-1..3 weeks and recompute the SAME lag grid. That gives
an empirical noise band per lag. A real widening puts k=0 and k=1 outside the band and leaves k=4
inside it.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))

d = px["US500"].dropna(subset=["open", "close"])
r = ((d.open / d.close.shift() - 1) * BP).dropna()


def lag_grid(series, dates, kmax=5):
    """Mean return on the session k steps BEFORE each event date, k=0..kmax-1."""
    pos = pd.Series(np.arange(len(series)), index=series.index)
    ev = pos.reindex(dates).dropna().astype(int)
    out = []
    for k in range(kmax):
        sel = ev - k
        sel = sel[sel >= 0]
        out.append(series.iloc[sel.values])
    return out


for era in [("1999-01-01", "2010-12-31"), ("2013-01-01", "2026-12-31")]:
    s = r[(r.index >= era[0]) & (r.index <= era[1])]
    real = lag_grid(s, FOMC)
    pls = [lag_grid(s, FOMC + pd.Timedelta(weeks=w)) for w in (-3, -2, -1, 1, 2, 3)]
    print(f"\n=== US500 overnight, {era[0][:4]}-{era[1][:4]} " + "=" * 40)
    print(f"{'lag':>4s} {'n':>4s} {'real bp':>9s} {'t':>6s} | {'placebo mean':>13s} "
          f"{'placebo sd':>11s} | {'z vs placebo':>13s}")
    for k in range(5):
        a = real[k]
        pm = np.array([p[k].mean() for p in pls])
        z = (a.mean() - pm.mean()) / (pm.std(ddof=1) + 1e-12)
        t = a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))
        flag = "  <-- outside placebo band" if abs(z) > 2 else ""
        print(f"{k:>4d} {len(a):>4d} {a.mean():>+9.2f} {t:>+6.2f} | {pm.mean():>+13.2f} "
              f"{pm.std(ddof=1):>11.2f} | {z:>+13.2f}{flag}")

print("""
READ: t is 'is this lag positive'. z is 'is this lag different from the same lag measured against
a calendar with no announcements on it'. Only z survives the fact that 20 cells were examined.""")

# --- if k=0 and k=1 are both real, what does holding BOTH nights actually pay? ------------------
print("\n" + "=" * 78)
print("THE TWO-NIGHT HOLD — enter 2 sessions early, exit at the usual time (2013-2026)")
print("=" * 78)
s = r[r.index >= "2013-01-01"]
g = lag_grid(s, FOMC)
n = min(len(g[0]), len(g[1]))
both = g[0].values[-n:] + g[1].values[-n:]          # two consecutive overnight bars, compounded ~additively
RT = 1.77                                            # measured FTMO US500 round trip, #037
print(f"  one night  (k=0)      {g[0].mean():+7.2f} bp gross   net of one round trip "
      f"{g[0].mean() - RT:+7.2f} bp")
print(f"  two nights (k=0+k=1)  {both.mean():+7.2f} bp gross   net of one round trip "
      f"{both.mean() - RT:+7.2f} bp")
print(f"    sd {both.std(ddof=1):6.1f} vs one-night {g[0].std(ddof=1):6.1f}   "
      f"per-event Sharpe {both.mean() / both.std(ddof=1):+.3f} vs {g[0].mean() / g[0].std(ddof=1):+.3f}")
print("  NB the second night costs NO extra round trip — you hold through — but it does add one")
print("  more overnight of swap exposure, which #037's 18:05 entry currently dodges. That is the")
print("  gate this idea has to pass before it is worth anything.")
