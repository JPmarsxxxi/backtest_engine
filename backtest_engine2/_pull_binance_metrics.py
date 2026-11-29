"""Bank the Binance USD-M futures `metrics` archive (5-min OI + long/short ratios) + 5m klines.
Free, no key. metrics available from 2020-09-01. Reusable for any USDT-perp symbol."""
import urllib.request, io, zipfile, pandas as pd, numpy as np, datetime as dt, os, sys
from concurrent.futures import ThreadPoolExecutor
B="https://data.binance.vision/data/futures/um"
DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data")
def _get(u,t=60): return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=t)
def _csv(u,**kw):
    z=zipfile.ZipFile(io.BytesIO(_get(u).read())); return pd.read_csv(z.open(z.namelist()[0]),**kw)

def pull_metrics(sym="BTCUSDT", start=dt.date(2020,9,1), end=None, workers=16):
    end=end or dt.date.today()-dt.timedelta(days=1)
    days=[start+dt.timedelta(days=i) for i in range((end-start).days+1)]
    def one(d):
        try: return _csv(f"{B}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip")
        except Exception: return None
    with ThreadPoolExecutor(workers) as ex: fr=list(ex.map(one,days))
    miss=[d for d,f in zip(days,fr) if f is None]
    df=pd.concat([f for f in fr if f is not None],ignore_index=True)
    df['t']=pd.to_datetime(df['create_time'])
    df=df.sort_values('t').drop_duplicates('t').reset_index(drop=True)
    return df, miss

def pull_klines_5m(sym="BTCUSDT", start=dt.date(2020,9,1), end=None, workers=12):
    end=end or dt.date.today()
    months=sorted({(start+dt.timedelta(days=i)).strftime("%Y-%m") for i in range((end-start).days+1)})
    cols=['ot','o','h','l','c','v','ct','qv','n','tbv','tbq','ig']
    def one(m):
        try: return _csv(f"{B}/monthly/klines/{sym}/5m/{sym}-5m-{m}.zip",header=None,names=cols)
        except Exception: return None
    with ThreadPoolExecutor(workers) as ex: fr=list(ex.map(one,months))
    miss=[m for m,f in zip(months,fr) if f is None]
    # current month falls back to daily files
    dayfr=[]
    for m in miss:
        y,mo=int(m[:4]),int(m[5:])
        d0=dt.date(y,mo,1)
        for i in range(31):
            d=d0+dt.timedelta(days=i)
            if d.month!=mo or d>end: break
            try: dayfr.append(_csv(f"{B}/daily/klines/{sym}/5m/{sym}-5m-{d:%Y-%m-%d}.zip",header=None,names=cols))
            except Exception: pass
    k=pd.concat([f for f in fr if f is not None]+dayfr,ignore_index=True)
    for c in ['ot','o','h','l','c','v','n','tbv']: k[c]=pd.to_numeric(k[c],errors='coerce')
    k=k.dropna(subset=['ot','c'])
    k['t']=pd.to_datetime(k.ot,unit='us' if k.ot.max()>1e15 else 'ms')
    return k[['t','o','h','l','c','v','n','tbv']].sort_values('t').drop_duplicates('t').reset_index(drop=True), miss

if __name__=="__main__":
    sym=sys.argv[1] if len(sys.argv)>1 else "BTCUSDT"
    print(f"pulling metrics for {sym} ...",flush=True)
    m,miss=pull_metrics(sym)
    print(f"  metrics rows={len(m):,}  {m.t.min()} -> {m.t.max()}  missing days={len(miss)}")
    print(f"pulling 5m klines ...",flush=True)
    k,kmiss=pull_klines_5m(sym)
    print(f"  klines  rows={len(k):,}  {k.t.min()} -> {k.t.max()}  months via daily fallback={kmiss}")
    d=m.merge(k,on='t',how='inner').reset_index(drop=True)
    p=os.path.join(DATA,f"{sym.lower()}_metrics_5m.parquet"); d.to_parquet(p)
    print(f"  merged rows={len(d):,}  -> {p}")

def pull_funding(sym="BTCUSDT", start="2019-09", end=None, workers=12):
    """8-hourly funding rate history from the monthly archive."""
    import datetime as _dt
    end=end or _dt.date.today().strftime("%Y-%m")
    months=[]; y,m=int(start[:4]),int(start[5:])
    while f"{y:04d}-{m:02d}"<=end:
        months.append(f"{y:04d}-{m:02d}"); m+=1
        if m>12: m=1; y+=1
    def one(mo):
        try: return _csv(f"{B}/monthly/fundingRate/{sym}/{sym}-fundingRate-{mo}.zip")
        except Exception: return None
    with ThreadPoolExecutor(workers) as ex: fr=[f for f in ex.map(one,months) if f is not None]
    f=pd.concat(fr,ignore_index=True)
    f['t']=pd.to_datetime(pd.to_numeric(f['calc_time'],errors='coerce'),unit='ms')
    f['funding']=pd.to_numeric(f['last_funding_rate'],errors='coerce')
    return f.dropna(subset=['t','funding'])[['t','funding']].sort_values('t').drop_duplicates('t').reset_index(drop=True)
