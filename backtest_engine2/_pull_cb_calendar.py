"""_pull_cb_calendar — scheduled ECB / BoJ policy-announcement dates, free, no API key.

Built 2026-08-15 for Arc A (does #037's pre-announcement premium travel to other central banks?).
Companion to _pull_macro_calendar.py, which already banks the FOMC dates; this file adds the two
other banks whose own index CFDs FTMO quotes (ECB -> GER40/EU50, BoJ -> JP225).

SOURCES (both official, both keyless, both structural rather than text-scraped):
  * ECB   https://www.ecb.europa.eu/press/govcdec/mopo/<Y>/html/index_include.en.html
          The visible /index.en.html is a JS shell (identical bytes for every year) — the _include
          file is the real list. Entries are <dt isoDate="YYYY-MM-DD"> + a <dd> title, so the date
          comes from a machine-readable attribute, not from parsing "12 December 2019".
          We keep ONLY titles that are exactly the scheduled "Monetary policy decisions" release,
          which is published at the decision-day press conference. Ad-hoc/emergency decisions carry
          different titles and are correctly excluded: the hypothesis is about SCHEDULED, dated
          uncertainty (same rule that drops FOMC "Conference Call" entries).
  * BoJ   https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_<Y>/index.htm
          The per-year MINUTES listing links one file per Monetary Policy Meeting as
          /minu_<Y>/g<YYMMDD>.htm (1998-2009) or .pdf (2010+) — the meeting's LAST day, which is
          the announcement day, is IN THE URL. No natural-language date parsing at all, so there
          is nothing to get subtly wrong.
          Minutes appear ~1 month after the meeting, so the most recent 1-2 meetings are missing
          from it; the Summary of Opinions listing (/opinion_<Y>/opi<YYMMDD>.pdf, 2016+) appears
          ~10 days after and fills that tail. We take the UNION.
          Rejected alternative: the decision statements /mopo/mpmdeci/state_<Y>/k<YYMMDD>a.htm are
          the most direct encoding but that URL scheme only exists from 2018 — it returned 66
          dates against the minutes route's ~250.

WHY NO BoE: probed 2026-08-15 and abandoned. bankofengland.co.uk serves its news listings via JS
behind Akamai, /sitemap.xml 500s, the MPS URL slug changed across site redesigns, and the
same-day-summary regime only starts Aug 2015 anyway. Recorded as a known data gap — the UK leg is
also the weakest on the PRICE side (Yahoo's ^FTSE open equals the previous close on 68% of days),
so UK100 is dropped from Arc A on two independent grounds, not one.

Output: data/cb_event_calendar.parquet  [date, event]  with event in {ECB, BOJ}
"""
import re
import sys
import time
import urllib.request

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36",
      "Accept-Language": "en-GB,en;q=0.9"}

ECB_URL = "https://www.ecb.europa.eu/press/govcdec/mopo/{y}/html/index_include.en.html"
BOJ_MINU = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_{y}/index.htm"
BOJ_OPIN = "https://www.boj.or.jp/en/mopo/mpmsche_minu/opinion_{y}/index.htm"

# <dt isoDate="2019-12-12">...</dt><dd>...<div class="title"><a ...>Monetary policy decisions</a>
ECB_ENTRY = re.compile(
    r'<dt\s+isoDate="(\d{4}-\d{2}-\d{2})"[^>]*>.*?<dd>.*?<div class="title">\s*<a[^>]*>([^<]*)</a>',
    re.S)
BOJ_MEET = re.compile(r'href="[^"]*/(?:minu_\d{4}/g|opinion_\d{4}/opi)(\d{6})\.(?:htm|pdf)"')

# published announcement dates used to VALIDATE each parser (from the banks' own statements)
CHECKS = {
    ("ECB", 2019): ["2019-01-24", "2019-03-07", "2019-04-10", "2019-06-06",
                    "2019-07-25", "2019-09-12", "2019-10-24", "2019-12-12"],
    ("ECB", 2015): ["2015-01-22", "2015-03-05", "2015-04-15", "2015-06-03",
                    "2015-07-16", "2015-09-03", "2015-10-22", "2015-12-03"],
    ("BOJ", 2019): ["2019-01-23", "2019-03-15", "2019-04-25", "2019-06-20",
                    "2019-07-30", "2019-09-19", "2019-10-31", "2019-12-19"],
    # 2005 = the 14-15 meetings/yr era, to prove the old .htm listing parses as well as the new
    ("BOJ", 2005): ["2005-01-19", "2005-02-17", "2005-03-16", "2005-04-06", "2005-04-28",
                    "2005-05-20", "2005-06-15", "2005-07-13", "2005-07-27", "2005-08-09",
                    "2005-09-08", "2005-10-12", "2005-10-31", "2005-11-18", "2005-12-16"],
}


def get(url, tries=4, timeout=60):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None                       # year simply does not exist yet / any more
            last = e
        except Exception as e:
            last = e
        time.sleep(2 * (k + 1))
    print(f"   ! give up on {url}: {type(last).__name__}", file=sys.stderr)
    return None


def ecb_year(y):
    html = get(ECB_URL.format(y=y))
    if not html:
        return []
    out = []
    for iso, title in ECB_ENTRY.findall(html):
        if title.strip().lower() == "monetary policy decisions":
            out.append(pd.Timestamp(iso))
    return sorted(set(out))


def boj_year(y):
    out = []
    for tmpl in (BOJ_MINU, BOJ_OPIN):
        html = get(tmpl.format(y=y))
        if not html:
            continue
        for ymd in BOJ_MEET.findall(html):
            yy = int(ymd[:2])
            cent = 1900 if yy >= 90 else 2000            # g981216 is 1998, g260123 is 2026
            out.append(pd.Timestamp(f"{cent + yy}-{ymd[2:4]}-{ymd[4:6]}"))
    # A per-year listing links only its own year's meetings, but the union of two listings can
    # repeat a meeting — set() collapses that. No adjacent-date de-dup here (unlike the FOMC page):
    # these URLs already name the meeting's LAST day, so consecutive dates would be two real
    # meetings, and BoJ genuinely held back-to-back-week meetings in the 1998-2001 era.
    return sorted({d for d in out if d.year == y})


if __name__ == "__main__":
    rows, per = [], {}
    for tag, fn, y0 in (("ECB", ecb_year, 1999), ("BOJ", boj_year, 1998)):
        got = []
        for y in range(y0, 2027):
            d = fn(y)
            if d:
                got += d
                per[(tag, y)] = len(d)
        got = sorted(set(got))
        rows += [{"date": x, "event": tag} for x in got]
        print(f"{tag}: {len(got):4d} dates  {got[0].date()} -> {got[-1].date()}")
        s = pd.Series({y: n for (t, y), n in per.items() if t == tag})
        print(f"      per year: {s.to_dict()}")

    print("\nVALIDATION vs published announcement dates:")
    ok = True
    cal = pd.DataFrame(rows)
    for (tag, y), exp in CHECKS.items():
        sub = cal[(cal.event == tag) & (cal.date.dt.year == y)].date
        got = [str(d.date()) for d in sorted(sub)]
        match = got == exp
        ok &= match
        print(f"  {tag} {y}: {'MATCH' if match else 'MISMATCH'}")
        if not match:
            print(f"     expected {exp}\n     got      {got}")

    cal = cal.sort_values("date").reset_index(drop=True)
    cal.to_parquet("data/cb_event_calendar.parquet", index=False)
    print(f"\nsaved data/cb_event_calendar.parquet  {len(cal)} rows")
    if not ok:
        print("\n!! PARSER FAILED VALIDATION — do not use this calendar until fixed.")
        sys.exit(1)
