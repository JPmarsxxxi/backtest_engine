"""Does 'panel contains a Statement link' cleanly identify FOMC ANNOUNCEMENT dates?

Found via #037 Cell 2: the calendar had 9 meetings in 2003 because the Fed's own 2003 page lists
BOTH "September 15 Meeting" and "September 16 Meeting". Inspecting the panels:
    Sept 15 -> Beige Book, Minutes            (no Statement -> not an announcement)
    Sept 16 -> Beige Book, Minutes, Statement (announcement)
The hypothesis is about a SCHEDULED, DATED policy announcement, so "published a Statement" is the
definition we actually want, not "appeared on the calendar".

Before adopting the rule, check it does not silently drop legitimate meetings in earlier years —
the Fed's page markup changes over time and a rule that works in 2003 may fail in 1995.
"""
import re
import time

import httpx
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
FED_HIST = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"
MONTHS = ("January February March April May June July August September October November December").split()
M2N = {m: i + 1 for i, m in enumerate(MONTHS)}
M2N.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
MO = "|".join(MONTHS + [m[:3] for m in MONTHS])

# split the page into per-meeting panels so a Statement link can be attributed to ONE meeting
PANEL = re.compile(
    r"<h5>\s*(" + MO + r")(?:/(" + MO + r"))?\s+(\d{1,2})(?:-(\d{1,2}))?\s+"
    r"(Meeting|Conference Call)[^<]*</h5>(.*?)(?=<h5>|\Z)", re.S)


def year_panels(client, year):
    r = client.get(FED_HIST.format(y=year), headers=UA, timeout=60)
    if r.status_code != 200:
        return None
    out = []
    for m1, m2, d1, d2, kind, body in PANEL.findall(r.text):
        mo, day = (M2N[m2], int(d2 or d1)) if m2 else (M2N[m1], int(d2 or d1))
        try:
            dt = pd.Timestamp(year=year, month=mo, day=day)
        except ValueError:
            continue
        out.append({"date": dt, "kind": kind,
                    "stmt": bool(re.search(r">\s*Statement\s*</a>", body))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(f"{'year':<6} {'panels':>7} {'meetings':>9} {'w/ stmt':>8} {'dropped (no statement)'}")
    with httpx.Client(follow_redirects=True) as client:
        for y in range(1994, 2021):
            df = year_panels(client, y)
            time.sleep(0.4)
            if df is None or not len(df):
                print(f"{y:<6} PAGE MISSING")
                continue
            mtg = df[df.kind == "Meeting"]
            keep = mtg[mtg.stmt]
            drop = mtg[~mtg.stmt]
            flag = "  <-- CHECK" if len(keep) not in (8,) else ""
            print(f"{y:<6} {len(df):>7} {len(mtg):>9} {len(keep):>8}  "
                  f"{[str(d.date()) for d in drop.date]}{flag}")
