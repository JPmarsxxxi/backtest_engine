"""ArcA probe 2b — the ECB/BoE index pages are JS shells (same byte count for different years).
Hunt for the underlying include/JSON the shell loads.

ECB convention: <page>/index.en.html is a shell; the real list is <page>/index_include.en.html.
BoE convention: listing pages hit a JSON search API.
"""
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126 Safari/537.36",
      "Accept-Language": "en-GB,en;q=0.9"}


def fetch(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


# 1. what does the ECB shell actually request?
try:
    _, body = fetch("https://www.ecb.europa.eu/press/govcdec/mopo/2019/html/index.en.html")
    hits = sorted(set(re.findall(r'["\'](/[^"\']*?(?:include|\.json|\.xml)[^"\']*)["\']', body)))
    print("ECB shell references:")
    for h in hits[:25]:
        print("   ", h)
except Exception as e:
    print("ECB shell ERR", e)

print()
for u in ["https://www.ecb.europa.eu/press/govcdec/mopo/2019/html/index_include.en.html",
          "https://www.ecb.europa.eu/press/pr/date/2019/html/index_include.en.html",
          "https://www.ecb.europa.eu/rss/press.html",
          "https://www.ecb.europa.eu/press/rss/press.xml"]:
    try:
        c, b = fetch(u)
        print(f"{c} {len(b):8,d} B  {u}")
        print("      ", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", b[:1200]))[:300])
    except Exception as e:
        print(f"ERR {u}  {type(e).__name__}: {str(e)[:60]}")

print()
# 2. BoE: does the upcoming-dates page carry PAST dates too, and in what markup?
try:
    _, b = fetch("https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates")
    txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", b))
    i = txt.find("MPC")
    print("BoE upcoming-mpc-dates text sample:")
    print("   ", txt[i:i + 700])
except Exception as e:
    print("BoE ERR", e)
