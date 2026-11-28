"""ArcA probe 2d — BoJ + BoE: find the date tokens inside the pages that returned 200."""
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


MON = "January|February|March|April|May|June|July|August|September|October|November|December"

print("=== BoJ mpr_2019 : date tokens & anchors ==========================")
c, b = fetch("https://www.boj.or.jp/en/mopo/mpmdeci/mpr_2019/index.htm")
print(" 'Month D, YYYY':", re.findall(rf"(?:{MON})\s+\d{{1,2}},\s+20\d\d", b)[:20])
print(" anchors k*.htm :", sorted(set(re.findall(r'href="([^"]*k\d{6}[a-z]?\.htm[^"]*)"', b)))[:12])
i = b.find("Statement on Monetary Policy")
print(" context:", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", b[max(0, i - 400):i + 400])))

print("\n=== BoJ mpmsche_minu : past MPM dates =============================")
c, b = fetch("https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm")
print(" links:", sorted(set(re.findall(r'href="([^"]*(?:sche|minu|release)[^"]*)"', b)))[:25])

print("\n=== BoE news listing : dates ======================================")
u = ("https://www.bankofengland.co.uk/news/news?NewsTypes=ce90163e489841e0b66d06243d35d5cb"
     "&Taxonomies=&InfiniteScrolling=False&Direction=Latest")
c, b = fetch(u)
print(" 'DD Month YYYY':", re.findall(rf"\d{{1,2}}\s+(?:{MON})\s+20\d\d", b)[:20])
print(" <time>        :", re.findall(r"<time[^>]*>([^<]+)</time>", b)[:20])
print(" release-date  :", re.findall(r'release-date[^>]*>\s*([^<]{4,30})', b)[:20])
j = b.find("Monetary Policy Summary")
print(" context:", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", b[max(0, j - 500):j + 300])))
