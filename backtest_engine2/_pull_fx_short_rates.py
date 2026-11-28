"""Pull per-currency central-bank POLICY RATES from BIS (reachable from host; FRED/Stooq are blocked).

Source: BIS bulk dataset WS_CBPOL (daily policy rates, all central banks, one file), keyless.
Policy rate = the clean carry anchor per currency; step function (holds until the CB changes it) so
forward-fill between prints is the correct, point-in-time treatment (the rate known on day t is the last
announced rate). Output: data/fx_short_rates.parquet  (wide daily panel, columns = currencies, values = %/yr).

Banked reusable puller (convention: _pull_*). Re-run to refresh.
"""
import urllib.request, io, zipfile
import pandas as pd

URL = "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip"
CCY = {'US': 'USD', 'XM': 'EUR', 'GB': 'GBP', 'JP': 'JPY',
       'AU': 'AUD', 'NZ': 'NZD', 'CH': 'CHF', 'CA': 'CAD'}
FREQ, RA = 'FREQ:Frequency', 'REF_AREA:Reference area'
TP, OV = 'TIME_PERIOD:Time period or range', 'OBS_VALUE:Observation Value'


def pull(start='2015-01-01'):
    req = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
    raw = urllib.request.urlopen(req, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)

    df = df[df[FREQ] == 'D: Daily'].copy()
    df['ccy'] = df[RA].str.slice(0, 2).map(CCY)
    df = df[df['ccy'].notna()]
    df['date'] = pd.to_datetime(df[TP], errors='coerce')
    df = df.dropna(subset=['date'])
    df['rate'] = pd.to_numeric(df[OV], errors='coerce')

    panel = df.pivot_table(index='date', columns='ccy', values='rate', aggfunc='last').sort_index()
    # daily calendar + forward-fill (policy rate holds until next change = PIT correct)
    full = pd.date_range(panel.index.min(), panel.index.max(), freq='D')
    panel = panel.reindex(full).ffill()
    panel = panel[panel.index >= pd.Timestamp(start)]
    panel.index.name = 'date'
    return panel[list(CCY.values())]


if __name__ == '__main__':
    panel = pull()
    out = 'data/fx_short_rates.parquet'
    panel.to_parquet(out)
    print(f"saved {out}  shape={panel.shape}  {panel.index.min().date()} -> {panel.index.max().date()}")
    print("\ncoverage (first valid date & latest rate per currency):")
    for c in panel.columns:
        s = panel[c].dropna()
        print(f"  {c}: {s.index.min().date()} -> {s.index.max().date()}   latest {s.iloc[-1]:.3f}%   (n={len(s)})")
    print("\nlatest snapshot (all currencies):")
    print(panel.dropna(how='all').iloc[-1].to_string())
