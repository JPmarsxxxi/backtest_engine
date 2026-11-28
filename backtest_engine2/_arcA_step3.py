"""Arc A / Step 3 — does #037's pre-announcement overnight premium exist outside the US?

#037: hold the OVERNIGHT immediately before a scheduled FOMC announcement day (buy the 16:00 close
of D-1, sell the 09:30 open of D). That window is entirely BEFORE the 14:00 ET decision.

The same geometry holds for the other two banks, which is what makes this a clean replication
rather than a new idea:
    Fed  14:00 ET   vs SPX session 09:30-16:00 ET      -> decision INSIDE day D's session
    ECB  13:45/14:15 CET vs DAX session 09:00-17:30 CET -> decision INSIDE day D's session
    BoJ  ~11:30-12:30 JST vs N225 session 09:00-15:00 JST -> decision INSIDE day D's session
In all three the close_{D-1} -> open_D bar is 100% pre-announcement. One window, three banks.

TWO SEPARATE HYPOTHESES, because the literature splits them:
  A1  each index ahead of its OWN central bank        window = overnight (close_{D-1} -> open_D)
  A2  each index ahead of the FOMC                    window = full day  (close_{D-1} -> close_D)
      A2 uses close-to-close because for a non-US market the ENTIRE day-D session precedes
      14:00 ET: the DAX shuts at 17:30 CET = 11:30 ET, the Nikkei at 15:00 JST = 02:00 ET. So the
      whole local day is inside the pre-FOMC window, and close-to-close is the honest span.
      (Lucca-Moench 2015 report the pre-FOMC drift is global in equities but do NOT find it ahead
      of the ECB's own meetings. A1 failing while A2 holds would REPLICATE them, not refute us.)

Every cohort is reported against the always-on baseline on the same window, per
[[selectivity-must-pay]]: an event book that earns less per year than simply always holding is a
size TILT, not a product. That is the rule #037 was caught by at Stage 7, so it is applied here at
Step 3 instead.

No costs yet — this is the gross-ceiling read. Cost gate comes next, and only if there is anything
to gate.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
meta = pd.read_parquet(f"{DATA}\\world_indices_meta.parquet")
cb = pd.read_parquet(f"{DATA}\\cb_event_calendar.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
cal = pd.concat([cb, mac[mac.event == "FOMC"]], ignore_index=True)

EVENTS = {t: pd.DatetimeIndex(sorted(g.date.unique())) for t, g in cal.groupby("event")}
print("calendars: " + "  ".join(f"{k} n={len(v)} {v.min().date()}..{v.max().date()}"
                                for k, v in EVENTS.items()))

# 2008 carries UNSCHEDULED emergency meetings in both the ECB (13 vs the usual 12) and BoJ (18 vs
# 14) counts. They are a handful of events out of ~700 and we cannot separate them from the URL
# alone, so they stay in; the per-year table below is where they would show up as an outlier.
START = "1999-01-01"                      # ECB inception; everything is comparable from here


def welch(a, b):
    """t for mean(a) - mean(b), unequal variance. Event samples are ~1% the size of the baseline,
    so a pooled-variance t would be quietly wrong."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    return (a.mean() - b.mean()) / np.sqrt(va + vb)


def windows(df):
    """The three spans a daily OHLC bar can express, in bp."""
    return pd.DataFrame({
        "on":   (df.open / df.close.shift() - 1) * BP,     # overnight, close_{D-1} -> open_D
        "sess": (df.close / df.open - 1) * BP,             # the local session itself
        "day":  (df.close / df.close.shift() - 1) * BP,    # close_{D-1} -> close_D
    })


rows = []
for label in meta.index:
    df = px[label].dropna(subset=["open", "close"])
    df = df[df.index >= START]
    if len(df) < 500:
        continue
    w = windows(df)
    own = meta.loc[label, "cb"]
    open_ok = bool(meta.loc[label, "open_usable"])

    tests = []
    if own in EVENTS and open_ok:
        tests.append(("A1 own-CB", own, "on"))
    if own in EVENTS:
        tests.append(("A1c own-CB", own, "day"))          # close-to-close cross-check of A1
    if label not in ("US500", "US500X"):
        tests.append(("A2 pre-FOMC", "FOMC", "day"))
    else:
        tests.append(("A2 pre-FOMC", "FOMC", "on")) if open_ok else None

    for name, ev, win in tests:
        r = w[win].dropna()
        dates = EVENTS[ev]
        flag = r.index.isin(dates)
        hit, miss = r[flag], r[~flag]
        n_cal = int(((dates >= r.index.min()) & (dates <= r.index.max())).sum())
        if len(hit) < 20:
            continue
        yrs = (r.index.max() - r.index.min()).days / 365.25
        rows.append({
            "index": label, "test": name, "event": ev, "win": win,
            "n": len(hit), "n_missed": n_cal - len(hit),
            "ev_bp": hit.mean(), "base_bp": miss.mean(),
            "t_ev": hit.mean() / (hit.std(ddof=1) / np.sqrt(len(hit))),
            "t_diff": welch(hit, miss),
            "hit_rate": float((hit > 0).mean()),
            # [[selectivity-must-pay]]: the two numbers that decide FORM, not just significance
            "ev_ret_yr": hit.sum() / BP / yrs,
            "alwayson_ret_yr": r.sum() / BP / yrs,
        })

t = pd.DataFrame(rows)

for name in ["A1 own-CB", "A1c own-CB", "A2 pre-FOMC"]:
    s = t[t.test == name]
    if not len(s):
        continue
    print(f"\n=== {name} " + "=" * (74 - len(name)))
    print(f"{'index':7s} {'ev':5s} {'win':5s} {'n':>4s} {'miss':>5s} {'event bp':>9s} "
          f"{'base bp':>8s} {'t(ev)':>6s} {'t(diff)':>8s} {'hit%':>6s} "
          f"{'event %/yr':>11s} {'always %/yr':>12s}")
    for _, r in s.iterrows():
        print(f"{r['index']:7s} {r.event:5s} {r.win:5s} {r.n:>4d} {r.n_missed:>5d} "
              f"{r.ev_bp:>+9.2f} {r.base_bp:>+8.2f} {r.t_ev:>+6.2f} {r.t_diff:>+8.2f} "
              f"{r.hit_rate:>5.1%} {r.ev_ret_yr:>+10.2%} {r.alwayson_ret_yr:>+11.2%}")

print("\nREAD: t(ev) tests 'is the event return > 0'. t(diff) tests 'is the event different from a")
print("normal day' — t(diff) is the one that matters, because a positive t(ev) on a window with a")
print("positive unconditional drift proves nothing.")
t.to_parquet(f"{DATA}\\arcA_step3.parquet")
