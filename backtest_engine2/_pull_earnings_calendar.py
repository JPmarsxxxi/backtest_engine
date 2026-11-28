"""_pull_earnings_calendar — historical earnings-release dates AND TIMES for the FTMO equities,
from SEC EDGAR. Free, keyless, authoritative, full history.

Built 2026-08-15 for Arc B ([[event-premium-arcs]]).

WHY EDGAR RATHER THAN AN EARNINGS-CALENDAR API: the free calendar APIs give ~4 recent quarters and
disagree with each other on dates. A company announcing results files an 8-K carrying **Item 2.02,
"Results of Operations and Financial Condition"**, on the day it reports. That filing is the legal
record of the announcement, EDGAR keeps all of it, and the JSON exposes `items` so the earnings
8-Ks can be separated from every other 8-K (departures, agreements, etc.) without reading text.

THE PART THAT MATTERS MOST FOR TRADING: `acceptanceDateTime` gives the WALL-CLOCK filing time. US
companies overwhelmingly report either BEFORE the open or AFTER the close, and which one decides
where the tradable window is:
    after close on day D   -> the reaction is the D -> D+1 OVERNIGHT, then D+1's session
    before open on day D   -> the reaction is the D-1 -> D overnight, then D's session
Getting this wrong shifts every event by a day and guarantees a meaningless result. No earnings
calendar API supplies it; EDGAR does.

LIMITATION, stated: EDGAR 8-Ks are for US domestic filers. The ~18 European names in the FTMO list
(ADSGn, ALVG, BAYGn, DBKGn, SIEGn, VOWG_p, MBG, BMW, AIRF, LVMH, TTE, SAN, IBE, RACE, ASML, AZN...)
file 20-F/6-K instead and are NOT covered here. Arc B therefore runs on the US subset.

Output: data/earnings_calendar.parquet  [ticker, cik, date, accept_et, when, form]
        `when` in {before_open, intraday, after_close}
"""
import json
import sys
import time
import urllib.request

import pandas as pd

UA = {"User-Agent": "finding-alphas research izzyjayp@gmail.com"}   # SEC requires a contact UA
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBS = "https://data.sec.gov/submissions/{f}"


def get(u, tries=4):
    last = None
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
        except Exception as e:
            last = e
            time.sleep(2 * (k + 1))
    print(f"   ! {u}: {type(last).__name__}", file=sys.stderr)
    return None


def rows_from(rec):
    """Pull the earnings 8-Ks out of one EDGAR filings block."""
    out = []
    items = rec.get("items") or [""] * len(rec["form"])
    for form, it, fd, acc in zip(rec["form"], items, rec["filingDate"], rec["acceptanceDateTime"]):
        if form != "8-K" or "2.02" not in (it or ""):
            continue
        out.append({"date": pd.Timestamp(fd), "accept_utc": pd.Timestamp(acc), "form": form})
    return out


def earnings_for(cik):
    j = get(SUBS.format(f=f"CIK{str(cik).zfill(10)}.json"))
    if j is None:
        return []
    s = json.loads(j)
    out = rows_from(s["filings"]["recent"])
    # older filings live in separate paginated files; without these the history stops ~5 years back
    for f in s["filings"].get("files", []):
        time.sleep(0.12)                       # SEC asks for <=10 req/s; stay well under
        b = get(SUBS.format(f=f["name"]))
        if b:
            out += rows_from(json.loads(b))
    return out


if __name__ == "__main__":
    specs = pd.read_parquet(f"{DATA}\\ftmo_specs.parquet")
    eq = specs[specs.path.str.startswith("Equities")].symbol.tolist()

    tmap = json.loads(get(TICKERS))
    m = {v["ticker"]: v["cik_str"] for v in tmap.values()}
    m["BRK.B"] = m.get("BRK-B", m.get("BRK.B"))                     # EDGAR uses a dash

    hit = {t: [m[t]] for t in eq if t in m and m[t]}
    miss = [t for t in eq if t not in hit]
    # PREDECESSOR CIKs. company_tickers.json maps a ticker to its CURRENT CIK only, so a company
    # that reincorporated or reorganised loses its whole pre-event history. Caught 2026-08-15 by
    # the per-ticker sanity count: XOM came back with ONE earnings 8-K (new CIK 2115436, created on
    # reincorporation) and DIS with 30 (CIK 1744489 is the post-Fox holdco, created 2019). Both
    # histories live under the old CIK. Any ticker returning far fewer than ~4/yr should be
    # suspected of this rather than accepted.
    for t, old in {"XOM": 34088, "DIS": 1001039}.items():
        if t in hit:
            hit[t].append(old)
    print(f"FTMO equities {len(eq)}  ->  matched to an EDGAR CIK: {len(hit)}")
    print(f"  not matched (expected: European filers use 20-F/6-K, no 8-K item 2.02):\n  {miss}")

    rows = []
    for i, (t, ciks) in enumerate(hit.items()):
        got = []
        for cik in ciks:
            got += earnings_for(cik)
            time.sleep(0.12)
        for r in got:
            r["ticker"], r["cik"] = t, ciks[0]
        rows += got
        print(f"  {t:6s} {len(got):4d} earnings 8-Ks" + ("  (+predecessor CIK)" if len(ciks) > 1 else ""),
              flush=True)

    cal = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "date"])

    # acceptanceDateTime is genuine UTC (the trailing Z is real): AAPL reports after the close and
    # stamps 20:30Z, which is 16:30 in July. Convert with a real timezone, NOT a fixed -4h — the
    # first version did that and was an hour wrong for every winter filing, which straddles the
    # 09:30 / 16:00 boundaries the `when` classification depends on.
    cal["accept_et"] = (cal.accept_utc.dt.tz_convert("America/New_York").dt.tz_localize(None))
    h = cal.accept_et.dt.hour + cal.accept_et.dt.minute / 60
    cal["when"] = pd.cut(h, [-1, 9.5, 16.0, 25], labels=["before_open", "intraday", "after_close"])
    cal = cal.sort_values(["ticker", "date"]).reset_index(drop=True)

    # COLLAPSE duplicate filings for one quarter. Some issuers file a second Item 2.02 8-K within
    # days (supplemental data, an investor deck). Two scheduled earnings events are never <45 days
    # apart, so a closer pair is one event reported twice — keep the FIRST, which is the one that
    # actually resolved the uncertainty. Caught by NKE returning 144 events for 22 years (6.5/yr
    # against an expected 4).
    gap = cal.groupby("ticker").date.diff().dt.days
    cal = cal[gap.isna() | (gap >= 45)].reset_index(drop=True)

    cal[["ticker", "cik", "date", "accept_et", "when", "form"]].to_parquet(
        f"{DATA}\\earnings_calendar.parquet", index=False)

    print(f"\nsaved data/earnings_calendar.parquet  {len(cal)} events  "
          f"{cal.date.min().date()} -> {cal.date.max().date()}")
    print(f"  tickers {cal.ticker.nunique()}   median events/ticker "
          f"{cal.groupby('ticker').size().median():.0f}")
    print(f"  timing split: {cal.when.value_counts().to_dict()}")

    # PER-TICKER COVERAGE AUDIT — a US large cap reports 4x/yr. Anything materially under that has
    # a data problem (predecessor CIK, late listing) and must be excluded per ticker-year rather
    # than silently averaged in.
    print("\n  coverage audit — events/yr per ticker, 2015-2026:")
    sub = cal[cal.date >= "2015-01-01"]
    rate = sub.groupby("ticker").size() / sub.groupby("ticker").date.agg(
        lambda s: max((s.max() - s.min()).days / 365.25, 0.5))
    bad = rate[(rate < 3.4) | (rate > 4.6)]
    print(f"    in range 3.4-4.6/yr: {int((~rate.index.isin(bad.index)).sum())}/{len(rate)} tickers")
    if len(bad):
        print(f"    OUT OF RANGE (inspect before use): "
              f"{ {k: round(v, 1) for k, v in bad.items()} }")
    first = sub.groupby("ticker").date.min()
    late = first[first > "2016-01-01"]
    if len(late):
        print(f"    history starts late: { {k: str(v.date()) for k, v in late.items()} }")
