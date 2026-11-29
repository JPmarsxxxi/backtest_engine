"""Poker lens: resolve Dukascopy instrument names for the 93 unpriced FTMO tables.

The feed 404s authoritatively for a name that does not exist, so probing one day is a
cheap way to establish the mapping instead of guessing it.
"""
import lzma, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import httpx, pandas as pd

BASE = "https://datafeed.dukascopy.com/datafeed"
DAY = pd.Timestamp("2026-08-13")

CAND = {
 # indices / cash
 "US500":"USA500IDXUSD","US100":"USATECHIDXUSD","US30":"USA30IDXUSD","US2000":"USSC2000IDXUSD",
 "GER40":"DEUIDXEUR","UK100":"GBRIDXGBP","JP225":"JPNIDXJPY","FRA40":"FRAIDXEUR",
 "SPN35":"ESPIDXEUR","AUS200":"AUSIDXAUD","EU50":"EUSIDXEUR","N25":"NLDIDXEUR",
 "HK50":"HKGIDXHKD","SUI20":"CHEIDXCHF","ITA40":"ITAIDXEUR",
 # energy / commodity
 "USOIL":"LIGHTCMDUSD","UKOIL":"BRENTCMDUSD","NATGAS":"GASCMDUSD","HEATOIL":"DIESELCMDUSD",
 # metals
 "XAUUSD":"XAUUSD","XAGUSD":"XAGUSD","XPTUSD":"XPTCMDUSD","XPDUSD":"XPDCMDUSD",
 "XCUUSD":"COPPERCMDUSD","XAUEUR":"XAUEUR","XAUAUD":"XAUAUD","XAGEUR":"XAGEUR","XAGAUD":"XAGAUD",
 # agriculture
 "COCOA":"COCOACMDUSD","COFFEE":"COFFEECMDUSX","CORN":"CORNCMDUSX","SOYBEAN":"SOYBEANCMDUSX",
 "WHEAT":"WHEATCMDUSX","COTTON":"COTTONCMDUSX","SUGAR":"SUGARCMDUSD",
 # crypto
 "BTCUSD":"BTCUSD","ETHUSD":"ETHUSD","LTCUSD":"LTCUSD","XRPUSD":"XRPUSD","BCHUSD":"BCHUSD",
 "ADAUSD":"ADAUSD","DOTUSD":"DOTUSD","SOLUSD":"SOLUSD","XLMUSD":"XLMUSD","LNKUSD":"LNKUSD",
 "UNIUSD":"UNIUSD","AAVUSD":"AAVUSD","DOGEUSD":"DOGEUSD","XMRUSD":"XMRUSD","ETCUSD":"ETCUSD",
 "AVAUSD":"AVAUSD","MATUSD":"MATICUSD","TRXUSD":"TRXUSD",
 # exotics
 "USDMXN":"USDMXN","USDZAR":"USDZAR","USDTRY":"USDTRY","USDSEK":"USDSEK","USDNOK":"USDNOK",
 "USDPLN":"USDPLN","USDHUF":"USDHUF","USDCZK":"USDCZK","USDSGD":"USDSGD","USDHKD":"USDHKD",
 "USDCNH":"USDCNH","USDILS":"USDILS","EURPLN":"EURPLN","EURNOK":"EURNOK","EURSEK":"EURSEK",
 "EURHUF":"EURHUF","EURCZK":"EURCZK","EURTRY":"EURTRY",
 # already-held equity CFD names, to test the Equities II (European) block
 "AIRF":"FR.AIRF","LVMH":"FR.LVMH","BAYGn":"DE.BAYN","SIEGn":"DE.SIE","VOWG_p":"DE.VOW3",
}

def probe(item):
    ftmo, dk = item
    url = f"{BASE}/{dk}/{DAY.year}/{DAY.month-1:02d}/{DAY.day:02d}/BID_candles_min_1.bi5"
    for a in range(3):
        try:
            r = httpx.get(url, timeout=30)
        except Exception:
            time.sleep(1.5); continue
        if r.status_code == 404: return (ftmo, dk, "404", 0)
        if r.status_code != 200: time.sleep(1.5); continue
        if not r.content: return (ftmo, dk, "empty", 0)
        try: raw = lzma.decompress(r.content)
        except lzma.LZMAError: return (ftmo, dk, "badlzma", 0)
        return (ftmo, dk, "OK", len(raw)//24)
    return (ftmo, dk, "transient", 0)

with ThreadPoolExecutor(max_workers=6) as ex:
    res = list(ex.map(probe, CAND.items()))
r = pd.DataFrame(res, columns=["ftmo", "dukas", "status", "bars"]).sort_values(["status", "ftmo"])
r.to_csv("lens_poker/p07_probe.csv", index=False)
print(r.to_string(index=False))
print()
print(r.status.value_counts().to_string())
