"""Arc C — build the EIA Weekly Petroleum Status Report release calendar, and probe WTI coverage.

EIA publishes the RULE but not a historical list: the WPSR goes out Wednesday 10:30 a.m. ET, and
slips to Thursday when a federal holiday falls earlier in the week. Rule-derivation is exactly the
step that quietly injected a phantom FOMC meeting in #037, so this calendar does not get used until
it is VALIDATED AGAINST THE PRICE DATA: the 10:30 print puts a large, unmistakable volatility spike
into WTI, so a correct calendar predicts where the spikes are. That validation lives in the next
script; this one builds the dates and checks Dukascopy actually has usable bars year by year.

Federal holidays come from pandas' USFederalHolidayCalendar — published years ahead, so
conditioning on them is point-in-time legitimate.
"""
import lzma
import struct
import time
import urllib.request

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
DUKA = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}
SYM = "LIGHTCMDUSD"

Y0, Y1 = 2013, 2026
hol = set(USFederalHolidayCalendar().holidays(start=f"{Y0}-01-01", end=f"{Y1}-12-31"))

rows = []
for wed in pd.date_range(f"{Y0}-01-01", f"{Y1}-12-31", freq="W-WED"):
    # EIA rule: a federal holiday Mon-Wed of the release week pushes the release to Thursday
    week = [wed - pd.Timedelta(days=k) for k in (2, 1, 0)]          # Mon, Tue, Wed
    shifted = any(d in hol for d in week)
    rel = wed + pd.Timedelta(days=1) if shifted else wed
    if rel in hol:                                                   # holiday on the Thursday too
        rel = rel + pd.Timedelta(days=1)
    rows.append({"release": rel, "week_wed": wed, "shifted": shifted,
                 "dow": rel.day_name(), "hhmm": "11:00" if shifted else "10:30"})

cal = pd.DataFrame(rows)
cal.to_parquet(f"{DATA}\\eia_wpsr_calendar.parquet", index=False)
print(f"EIA WPSR calendar {len(cal)} releases  {cal.release.min().date()} -> {cal.release.max().date()}")
print(f"  weekday split: {cal.dow.value_counts().to_dict()}")
print(f"  holiday-shifted: {int(cal.shifted.sum())} of {len(cal)} ({cal.shifted.mean():.1%})")
print(f"  per year: {cal.groupby(cal.release.dt.year).size().to_dict()}")
print("\n  NOTE the shifted releases are also moved to 11:00 ET. They are kept but FLAGGED, so the")
print("  analysis can test on the clean 10:30 Wednesdays and check the 11:00 Thursdays separately")
print("  rather than silently averaging two different events together.")


def probe(ts):
    """Does Dukascopy have real (v>0) 1-min bars for this day?"""
    url = (f"https://datafeed.dukascopy.com/datafeed/{SYM}/{ts.year}/{ts.month - 1:02d}/"
           f"{ts.day:02d}/BID_candles_min_1.bi5")
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=DUKA), timeout=60)
        b = r.read()
    except Exception as e:
        return f"ERR {type(e).__name__}"
    if not b:
        return "empty"
    raw = lzma.decompress(b)
    n = len(raw) // 24
    recs = [struct.unpack(">5if", raw[i * 24:(i + 1) * 24]) for i in range(n)]
    live = sum(1 for r_ in recs if r_[5] > 0)
    return f"{n:4d} bars, {live:4d} live ({live / max(n, 1):.0%})"


print(f"\nDukascopy {SYM} coverage — first release of each year:")
for y in range(Y0, 2027):
    d = cal[cal.release.dt.year == y]
    if not len(d):
        continue
    ts = d.release.iloc[0]
    print(f"  {ts.date()} ({ts.day_name()[:3]})  {probe(ts)}")
    time.sleep(0.4)
