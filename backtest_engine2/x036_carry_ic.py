"""#036 Step-3 cheap kill-test: does FX CARRY predict returns? Decay-first IC check, 2019-2026.

Signal: carry_X = policy_rate_X - policy_rate_USD  (per currency vs USD, from fx_short_rates.parquet).
Universe: 7 currencies vs USD  {EUR,GBP,AUD,NZD,JPY,CHF,CAD}  (fx_wide_m15.parquet, month-end).
Test (finding-alphas Step 3 + decay gate): monthly cross-sectional IC of carry vs NEXT-month return,
pooled + BY YEAR for sign-stability (the gate that killed #035 seas / #025). Two return targets:
  SPOT   = FX spot move only        (tests the UIP puzzle: do high-carry ccys depreciate away the carry?)
  TOTAL  = spot + carry earned      (the tradeable excess return)
Plus the classic long-top / short-bottom carry portfolio: Sharpe overall + by year.
NO costs here (gross signal check). If sign-unstable -> KILL before the engine notebook.
"""
import numpy as np
import pandas as pd
from scipy import stats

DIRECT = ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD']          # X/USD: long X = +logret
INV = {'USDJPY': 'JPY', 'USDCHF': 'CHF', 'USDCAD': 'CAD'}  # USD/X: long X = -logret
CCYS = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD']

px = pd.read_parquet('data/fx_wide_m15.parquet').sort_index()
px.index = pd.to_datetime(px.index)
daily = px.resample('1D').last().dropna(how='all')
me = daily.resample('ME').last()                          # month-end close
me.index = me.index.tz_localize(None)                     # drop tz to align with tz-naive rates

# ---- monthly SPOT log return of "long currency X funded in USD" ----
spot = pd.DataFrame(index=me.index)
for p in DIRECT:
    spot[p[:3]] = np.log(me[p]).diff()
for p, c in INV.items():
    spot[c] = -np.log(me[p]).diff()
spot = spot[CCYS]

# ---- carry signal: rate_X - rate_USD at each month-end ----
rates = pd.read_parquet('data/fx_short_rates.parquet')
rates.index = pd.to_datetime(rates.index)
r_me = rates.resample('ME').last()
carry = pd.DataFrame(index=me.index)
for c in CCYS:
    carry[c] = r_me[c] - r_me['USD']
carry = carry.reindex(me.index).ffill()

total = spot + (carry / 100.0) / 12.0                     # spot + monthly carry earned (rate in %)

# ---- align: signal at month t predicts return over t -> t+1 ----
common = spot.index
sig = carry.loc[common]
def monthly_ic(ret):
    ics = []
    for i in range(len(common) - 1):
        s = sig.iloc[i]; f = ret.iloc[i + 1]
        m = s.notna() & f.notna()
        if m.sum() >= 5:
            ics.append((common[i + 1], stats.spearmanr(s[m], f[m]).correlation))
    return pd.Series(dict(ics))

ic_spot = monthly_ic(spot)
ic_total = monthly_ic(total)

def summ(ic, label):
    t = ic.mean() / ic.std() * np.sqrt(len(ic))
    print(f"\n{label}: pooled IC {ic.mean():+.4f}  (t {t:+.2f}, n={len(ic)} months)")
    by = ic.groupby(ic.index.year).mean()
    print("  by year:", "  ".join(f"{y}:{v:+.3f}" for y, v in by.items()))
    print(f"  positive years: {(by > 0).sum()}/{len(by)}")

print("=" * 68)
print("#036 CARRY decay-first IC check  (2019-2026, 7 ccys vs USD, monthly)")
summ(ic_spot, "SPOT return (UIP puzzle test)")
summ(ic_total, "TOTAL excess return (tradeable)")

# ---- classic carry portfolio: long top-2 / short bottom-2 by carry, equal-wt, dollar-neutral ----
def carry_port(ret, k=2):
    rets = []
    for i in range(len(common) - 1):
        s = sig.iloc[i].dropna()
        if len(s) < 2 * k:
            continue
        longs = s.nlargest(k).index; shorts = s.nsmallest(k).index
        r = ret.iloc[i + 1]
        rets.append((common[i + 1], r[longs].mean() - r[shorts].mean()))
    return pd.Series(dict(rets))

port = carry_port(total)
sh = port.mean() / port.std() * np.sqrt(12)
print(f"\nCARRY PORTFOLIO (long top-2 / short bottom-2 carry, monthly, TOTAL ret, NO cost):")
print(f"  Sharpe {sh:+.2f}   mean {port.mean()*12*100:+.2f}%/yr   hit {100*(port>0).mean():.0f}%   n={len(port)}")
by = port.groupby(port.index.year).apply(lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan)
print("  Sharpe by year:", "  ".join(f"{y}:{v:+.2f}" for y, v in by.items()))
print(f"  positive years: {(by > 0).sum()}/{by.notna().sum()}")
