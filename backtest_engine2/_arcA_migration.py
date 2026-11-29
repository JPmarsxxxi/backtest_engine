"""Where did the European pre-FOMC premium GO? Three hypotheses, tested rather than asserted.

The setup that motivates the question: simple publication-decay does not fit. Arbitrage should kill
a premium hardest AT THE SOURCE, where capital is deepest. Instead the US window (#037) is flat
across all three eras (+14.4/+13.7/+16.3), Europe died, and Tokyo APPEARED (+0.5/+8.6/+19.2).
Something reallocated; it did not simply evaporate.

H1 MIGRATED IN TIME. If traders front-run "buy the day before the Fed", the compensation gets
   earned earlier and the window slides backwards: D-2, D-3 instead of D-1. Test: the same premium
   measured on each of the 5 sessions before the announcement, old era vs modern era. A premium
   that MOVED shows a peak that walks left. One that DIED shows a flat line.

H2 NEVER MIGRATED — IT BECAME CONDITIONAL ON UNCERTAINTY. A risk premium is payment for bearing
   uncertainty. 2011-2015 was ZIRP plus forward guidance: FOMC meetings had almost no uncertainty
   left in them, so there was nothing to be paid for. Inflation returned in 2021 and so did the
   premium. This predicts the premium is large when the meeting is genuinely LIVE and ~zero when it
   is not — in every era, including the dead one. Two point-in-time proxies for "live", both known
   in advance and neither requiring look-ahead:
     - VIX at the previous close (the price of uncertainty, quoted).
     - Whether the meeting carries a PRESS CONFERENCE + projections. Pre-Apr-2011: none. 2011-2018:
       only the four SEP meetings (Mar/Jun/Sep/Dec). 2019+: all of them. That schedule is published
       a year ahead, so conditioning on it is legitimate.

H3 MIGRATED TO WHATEVER NOW BEARS GLOBAL DOLLAR RISK. The pre-FOMC premium is compensation for
   holding dollar/global-risk exposure into the decision. European equities were a decent proxy for
   that in 1999-2010; after the euro crisis and ECB QE they traded their own story. The Nikkei,
   post-QQE, became the most dollar-sensitive major index (exporter-heavy, tracks USDJPY). If this
   is right the premium should live in dollar-cycle assets generally — USDJPY, EM equities, high
   yield, copper — not in equities-as-such.
"""
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36"}
CH = ("https://query1.finance.yahoo.com/v8/finance/chart/{s}"
      "?period1=0&period2=9999999999&interval=1d")

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def tstat(a):
    a = np.asarray(a, float)
    return a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))


def yahoo(sym, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(CH.format(s=urllib.parse.quote(sym)), headers=UA)
            j = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace"))
            r = j["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            df = pd.DataFrame({k2: q[k2] for k2 in ("open", "close")},
                              index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
            df.index = (df.index.tz_convert(r["meta"]["exchangeTimezoneName"])
                        .normalize().tz_localize(None))
            return df[~df.index.duplicated(keep="last")].sort_index().dropna()
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def sess(label):
    d = px[label].dropna(subset=["open", "close"])
    return ((d.close / d.open - 1) * BP).dropna()


def on(label):
    d = px[label].dropna(subset=["open", "close"])
    return ((d.open / d.close.shift() - 1) * BP).dropna()


# ================================================================================================
print("=" * 88)
print("H1  DID THE WINDOW SLIDE BACKWARDS? premium on each session before the announcement")
print("=" * 88)
print("    (k=0 is the announcement session itself; k=1 is the session before it, etc.)")
for label, get, era in [("GER40", sess, ("1999-01-01", "2010-12-31")),
                        ("GER40", sess, ("2013-01-01", "2026-12-31")),
                        ("US500", on, ("1999-01-01", "2010-12-31")),
                        ("US500", on, ("2013-01-01", "2026-12-31"))]:
    r = get(label)
    r = r[(r.index >= era[0]) & (r.index <= era[1])]
    idx = r.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    ev_pos = pos.reindex(FOMC).dropna().astype(int)          # FOMC days present in this series
    cells = []
    for k in range(0, 5):
        sel = ev_pos - k
        sel = sel[sel >= 0]
        v = r.iloc[sel.values]
        cells.append(f"k={k}: {v.mean():+7.2f} (t{tstat(v):+5.2f})")
    print(f"  {label:6s} {era[0][:4]}-{era[1][:4]}  " + "  ".join(cells))
print("\n  A premium that MIGRATED shows its peak walking to a higher k in the modern era.")
print("  A premium that DIED shows k=0 collapsing with nothing rising behind it.")

# ================================================================================================
print("\n" + "=" * 88)
print("H2  IS IT CONDITIONAL ON UNCERTAINTY, not on geography?")
print("=" * 88)
vix = yahoo("^VIX")
if vix is None:
    print("  ! VIX fetch failed — skipping the VIX split")
else:
    print(f"  VIX loaded {len(vix)} rows {vix.index.min().date()}..{vix.index.max().date()}")

# press-conference / SEP schedule, by published rule (known a year ahead, so PIT-legitimate)
def has_presser(d):
    if d < pd.Timestamp("2011-04-01"):
        return False                      # Bernanke's first presser was 27 Apr 2011
    if d < pd.Timestamp("2019-01-01"):
        return d.month in (3, 6, 9, 12)   # only the projection meetings
    return True                           # every meeting from 2019


for label, get, win in [("US500", on, "overnight"), ("GER40", sess, "session"),
                        ("JP225", sess, "session")]:
    r = get(label)
    print(f"\n  --- {label} ({win}) ---")
    for a, b in [("1999-01-01", "2010-12-31"), ("2011-01-01", "2015-12-31"),
                 ("2016-01-01", "2026-12-31"), ("1999-01-01", "2026-12-31")]:
        s = r[(r.index >= a) & (r.index <= b)]
        f = s.index[s.index.isin(FOMC)]
        if len(f) < 20:
            continue
        # split by ex-ante VIX: the PREVIOUS close, strictly known before the window opens
        if vix is not None:
            v = vix.close.reindex(s.index).ffill().shift(1)
            hi = v.reindex(f) > v.reindex(f).median()
            a_hi, a_lo = s.reindex(f)[hi.values], s.reindex(f)[~hi.values]
            vtxt = (f"VIX-hi {a_hi.mean():+7.2f} (t{tstat(a_hi):+5.2f})  "
                    f"VIX-lo {a_lo.mean():+7.2f} (t{tstat(a_lo):+5.2f})")
        else:
            vtxt = ""
        pc = np.array([has_presser(d) for d in f])
        ptxt = ""
        if pc.sum() >= 10 and (~pc).sum() >= 10:
            ptxt = (f" | presser {s.reindex(f)[pc].mean():+7.2f} "
                    f"(t{tstat(s.reindex(f)[pc]):+5.2f})  "
                    f"no-presser {s.reindex(f)[~pc].mean():+7.2f} "
                    f"(t{tstat(s.reindex(f)[~pc]):+5.2f})")
        print(f"    {a[:4]}-{b[:4]} n={len(f):>3d}  all {s.reindex(f).mean():+7.2f}  |  {vtxt}{ptxt}")

# ================================================================================================
print("\n" + "=" * 88)
print("H3  DID IT MOVE TO THE DOLLAR/RISK CYCLE RATHER THAN TO EQUITIES? (2013-2026, close-close)")
print("=" * 88)
PROX = {"USDJPY (dollar)": "JPY=X", "EM equities": "EEM", "high yield": "HYG",
        "copper": "HG=F", "gold": "GC=F", "dollar index": "DX-Y.NYB",
        "US small cap": "IWM", "EAFE": "EFA"}
print(f"{'asset':18s} {'n':>4s} {'event bp':>9s} {'base bp':>8s} {'t(diff)':>8s} {'hit':>6s}")
for name, sym in PROX.items():
    d = yahoo(sym)
    if d is None or len(d) < 500:
        print(f"{name:18s}  fetch failed / too short")
        continue
    r = ((d.close / d.close.shift() - 1) * BP).dropna()
    r = r[r.index >= "2013-01-01"]
    f = r.index.isin(FOMC)
    if f.sum() < 20:
        print(f"{name:18s}  too few events")
        continue
    print(f"{name:18s} {int(f.sum()):>4d} {r[f].mean():>+9.2f} {r[~f].mean():>+8.2f} "
          f"{welch(r[f], r[~f]):>+8.2f} {float((r[f] > 0).mean()):>5.1%}")
print("\n  NOTE: this is close-to-close on the announcement day, so for US-hours assets the window")
print("  STRADDLES the 14:00 ET decision — it measures the whole day, reaction included, not a")
print("  clean pre-announcement premium. Read it as 'where is FOMC day abnormal', not as a trade.")
