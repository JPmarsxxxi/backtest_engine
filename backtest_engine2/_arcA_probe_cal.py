"""ArcA probe 2 — which central-bank meeting-date sources are actually fetchable & parseable?

Arc A needs SCHEDULED, dated announcement dates for ECB / BoE / BoJ, the same way
_pull_macro_calendar.py gets them for the FOMC. Probe candidate official pages first; only build
a parser against one that returns real HTML.
"""
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36",
      "Accept-Language": "en-GB,en;q=0.9"}

URLS = [
    # --- ECB -------------------------------------------------------------------------------
    ("ECB govcdec idx",  "https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html"),
    ("ECB govcdec 2019", "https://www.ecb.europa.eu/press/govcdec/mopo/2019/html/index.en.html"),
    ("ECB pr mopo",      "https://www.ecb.europa.eu/press/pr/activities/mopo/html/index.en.html"),
    ("ECB mtg calendar", "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html"),
    # --- BoE -------------------------------------------------------------------------------
    ("BoE mpc dates",    "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates"),
    ("BoE mps list",     "https://www.bankofengland.co.uk/news/monetary-policy-summary-and-minutes"),
    ("BoE bankrate",     "https://www.bankofengland.co.uk/boeapps/database/Bank-Rate.asp"),
    # --- BoJ -------------------------------------------------------------------------------
    ("BoJ mpm idx",      "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm"),
    ("BoJ mpm release",  "https://www.boj.or.jp/en/mopo/mpmdeci/mpr_2019/index.htm"),
    ("BoJ mpm 2019",     "https://www.boj.or.jp/en/mopo/mpmsche_minu/index_2019.htm"),
]

DATEISH = re.compile(r"\b(20\d\d|19\d\d)\b")

for name, url in URLS:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=45) as r:
            body = r.read().decode("utf-8", "replace")
            code = r.status
        years = sorted(set(DATEISH.findall(body)))
        print(f"{code} {name:18s} {len(body):8,d} B  years seen: {years[:3]}..{years[-3:] if years else []}")
    except Exception as e:
        print(f"ERR {name:18s} {type(e).__name__}: {str(e)[:70]}")
