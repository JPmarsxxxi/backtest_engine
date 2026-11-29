"""ArcA probe 2c — pin down the exact ECB / BoJ / BoE per-year listings and see their real text."""
import io
import re
import sys
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36",
      "Accept-Language": "en-GB,en;q=0.9"}


def fetch(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def flat(html, n=900, skip=0):
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    return t[skip:skip + n]


print("=== ECB govcdec/mopo/2019 =========================================")
c, b = fetch("https://www.ecb.europa.eu/press/govcdec/mopo/2019/html/index_include.en.html")
print(flat(b, 900))
print("\n  date-like tokens:", re.findall(r"\d{1,2} \w+ 2019", flat(b, 40000))[:20])

print("\n=== BoJ mpr_2019 ==================================================")
c, b = fetch("https://www.boj.or.jp/en/mopo/mpmdeci/mpr_2019/index.htm")
print(flat(b, 900, skip=300))

print("\n=== BoJ mpmsche_minu index =========================================")
c, b = fetch("https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm")
print(flat(b, 1400, skip=200))

print("\n=== BoE news listing endpoints =====================================")
for u in ["https://www.bankofengland.co.uk/news/monetary-policy",
          "https://www.bankofengland.co.uk/news/news?NewsTypes=ce90163e489841e0b66d06243d35d5cb&Taxonomies=&InfiniteScrolling=False&Direction=Latest",
          "https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2019/september-2019"]:
    try:
        c, b = fetch(u)
        print(f"\n{c} {len(b):8,d} B  {u}")
        print("   ", flat(b, 400, skip=200))
    except Exception as e:
        print(f"ERR {u}\n     {type(e).__name__}: {str(e)[:80]}")
