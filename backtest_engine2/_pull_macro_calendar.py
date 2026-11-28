"""_pull_macro_calendar — scheduled US macro-announcement dates (FOMC / CPI / NFP), free, no API key.

Built 2026-08-13 for #037 (the event-axis hunt). This is the infrastructure the 2026-08-13 risk-model
session flagged as missing ("FOMC/CPI dates have no clean free source in what we've got").

SOURCES (both official, both keyless):
  * CPI + Employment Situation (NFP): ALFRED release-date lists
      https://alfred.stlouisfed.org/release/downloaddates?rid=<ID>&ff=txt
      rid 10 = Consumer Price Index (949 dates, 1949+), rid 50 = Employment Situation (863, 1955+).
      NOTE: rid 101 "FOMC Press Release" is USELESS — its release dates are stamped daily, not per
      meeting. Hence the separate Fed scrape below. (Checked 2026-08-13.)
  * FOMC: federalreserve.gov historical calendars, one page per year.
      Title formats seen: "January 29-30 Meeting" (2-day), "March 22 Meeting" (1-day),
      "April/May 30-1 Meeting" (straddles a month boundary).
      The ANNOUNCEMENT is the LAST day of the meeting — that is the date we keep.
      Unscheduled conference calls are titled "Conference Call" and are correctly excluded: the
      hypothesis is about SCHEDULED, dated uncertainty.

START YEAR 1994 is not arbitrary: the FOMC only began announcing policy decisions in Feb 1994.
Before that the event we are testing did not exist.

Output: data/macro_event_calendar.parquet  [date, event]  (one row per event-date)
"""
import re
import sys

import httpx
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
MONTHS = ("January February March April May June July August September October November December").split()
M2N = {m: i + 1 for i, m in enumerate(MONTHS)}
ALFRED = "https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"
FED_HIST = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"
FED_CUR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

# announcement dates used to VALIDATE the parser (from the Fed's published statements)
CHECKS = {
    2019: ["2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
           "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11"],
    2015: ["2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17",
           "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16"],
}

# month names AND 3-letter abbreviations — straddle titles use the short form ("Jan/Feb 31-1")
ABBR = [m[:3] for m in MONTHS]
M2N.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
MO = "|".join(MONTHS + ABBR)

TITLE = re.compile(
    r"(" + MO + r")"                        # first month
    r"(?:/(" + MO + r"))?"                  # optional second month (straddle)
    r"\s+(\d{1,2})(?:-(\d{1,2}))?"          # day, optional end-day
    r"\s+Meeting")

# current-page markup: <div class="fomc-meeting__month ...>January</...><div class="fomc-meeting__date">27-28*</div>
CUR_YEAR = re.compile(r">\s*(\d{4})\s+FOMC Meetings")
CUR_PAIR = re.compile(
    r'fomc-meeting__month[^>]*>\s*(?:<strong>)?\s*(' + MO + r')(?:/(' + MO + r'))?\s*(?:</strong>)?\s*</div>'
    r'\s*<div[^>]*fomc-meeting__date[^>]*>\s*([^<]+?)\s*</div>', re.S)


def alfred_dates(rid):
    t = httpx.get(ALFRED.format(rid=rid), headers=UA, timeout=60, follow_redirects=True).text
    return pd.to_datetime(sorted(set(re.findall(r"^(\d{4}-\d{2}-\d{2})$", t, re.M))))


def fomc_year(year, html=None):
    """Announcement dates (= last day of each scheduled meeting) for one year."""
    if html is None:
        r = httpx.get(FED_HIST.format(y=year), headers=UA, timeout=60, follow_redirects=True)
        if r.status_code != 200:
            return []
        html = r.text
    out = []
    for m1, m2, d1, d2 in TITLE.findall(html):
        if m2:                                    # "April/May 30-1" -> announcement = May 1
            mo, day = M2N[m2], int(d2 or d1)
        elif d2:                                  # "January 29-30"  -> announcement = Jan 30
            mo, day = M2N[m1], int(d2)
        else:                                     # "March 22"       -> announcement = Mar 22
            mo, day = M2N[m1], int(d1)
        try:
            out.append(pd.Timestamp(year=year, month=mo, day=day))
        except ValueError:
            print(f"   ! {year}: bad date {m1}/{m2} {d1}-{d2}", file=sys.stderr)
    return sorted(set(out))


def fomc_current(html):
    """Parse the CURRENT calendar page (2021+), which uses month/date divs instead of titles.
    Returns {year: [announcement dates]}. Skips administrative 'notation vote' entries."""
    marks = [(m.start(), int(m.group(1))) for m in CUR_YEAR.finditer(html)]
    out = {}
    for k, (pos, year) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(html)
        for m1, m2, dtxt in CUR_PAIR.findall(html[pos:end]):
            if "notation" in dtxt.lower():
                continue
            days = re.findall(r"\d{1,2}", dtxt)
            if not days:
                continue
            if m2:                                # "Apr/May" + "30-1" -> May 1
                mo, day = M2N[m2], int(days[-1])
            else:
                mo, day = M2N[m1], int(days[-1])  # last day of the meeting = announcement
            try:
                out.setdefault(year, []).append(pd.Timestamp(year=year, month=mo, day=day))
            except ValueError:
                print(f"   ! {year}: bad current-page date {m1}/{m2} {dtxt}", file=sys.stderr)
    return {y: sorted(set(v)) for y, v in out.items()}


if __name__ == "__main__":
    rows = []

    print("ALFRED release dates:")
    for rid, name in ((10, "CPI"), (50, "NFP")):
        d = alfred_dates(rid)
        d = d[d >= "1994-01-01"]
        rows += [{"date": x, "event": name} for x in d]
        print(f"  {name:<4} {len(d):4d} dates  {d.min().date()} -> {d.max().date()}")

    print("FOMC (federalreserve.gov, one page per year):")
    cur = httpx.get(FED_CUR, headers=UA, timeout=60, follow_redirects=True).text
    from_cur = fomc_current(cur)
    fomc, missing = [], []
    for y in range(1994, 2027):
        got = fomc_year(y) or from_cur.get(y, [])    # recent years live on the current calendar page
        if got:
            fomc += got
        else:
            missing.append(y)
    fomc = sorted(set(fomc))

    # De-dup adjacent dates. Two scheduled meetings are never 1 day apart (real gap is 5-7 weeks),
    # so a consecutive pair is always ONE meeting emitted twice by the page markup. Keep the LAST
    # day, consistent with "announcement = last day of the meeting".
    #   Found 2026-08-14 (#037 Cell 2): the 2003 page carries a "September 15 Meeting" panel whose
    #   Minutes link is 20030812.htm — it records the AUGUST minutes RELEASE, not a meeting. It was
    #   inflating 2003 to 9 events and trading one bogus eve.
    #   NB: filtering on "panel published a Statement" was tested and REJECTED — pre-1999 the Fed
    #   only issued statements when policy CHANGED (1996 had 1 of 8), and whether one appeared is
    #   known only after the fact. The meeting is the dated event; the statement is the outcome.
    dropped = [a for a, b in zip(fomc, fomc[1:]) if (b - a).days == 1]
    if dropped:
        print(f"  de-dup: dropped {len(dropped)} adjacent date(s): {[str(d.date()) for d in dropped]}")
    fomc = [d for d in fomc if d not in set(dropped)]

    rows += [{"date": x, "event": "FOMC"} for x in fomc]
    print(f"  FOMC {len(fomc):4d} dates  {fomc[0].date()} -> {fomc[-1].date()}")
    if missing:
        print(f"  ! no meetings parsed for: {missing}")

    per = pd.Series(1, index=pd.DatetimeIndex(fomc)).groupby(lambda d: d.year).sum()
    odd = per[(per < 7) | (per > 9)]
    print(f"  meetings/yr: median {per.median():.0f}" + (f"   ODD YEARS: {odd.to_dict()}" if len(odd) else "   (all years 7-9 OK)"))

    print("VALIDATION vs published announcement dates:")
    ok = True
    for y, exp in CHECKS.items():
        got = [str(d.date()) for d in fomc if d.year == y]
        match = got == exp
        ok &= match
        print(f"  {y}: {'MATCH' if match else 'MISMATCH'}")
        if not match:
            print(f"     expected {exp}\n     got      {got}")

    cal = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    cal.to_parquet("data/macro_event_calendar.parquet", index=False)
    print(f"\nsaved data/macro_event_calendar.parquet  {len(cal)} rows")
    print(cal.groupby([cal.date.dt.year, "event"]).size().unstack().tail(6).to_string())
    if not ok:
        print("\n!! PARSER FAILED VALIDATION — do not use this calendar until fixed.")
        sys.exit(1)
