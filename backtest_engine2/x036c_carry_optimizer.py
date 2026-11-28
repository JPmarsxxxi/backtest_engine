"""#036c Level-2 ablation: does the COST-AWARE OPTIMIZER mitigate the swap that killed carry?

Same carry book, net of REAL FTMO swap, three weightings (all judged on identical realized net returns):
  EQ  = equal-weight long top-2 / short bottom-2 carry   (what x036b killed at net -0.98)
  CB  = cost-BLIND optimizer  (alpha=carry, markup NOT in objective)
  CA  = cost-AWARE optimizer  (alpha=carry, per-side markup IS in objective -> should drop legs where markup>carry)

alpha = fair carry (the signal); holding cost = per-side broker markup (the tax). Realized return uses the
ACTUAL measured swap (= fair carry - markup). Rolling 24m covariance for risk.
"""
import numpy as np
import pandas as pd
from costaware_opt import optimize

DIRECT = ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD']
INV = {'USDJPY': 'JPY', 'USDCHF': 'CHF', 'USDCAD': 'CAD'}
CCYS = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD']
PAIR = {'EUR': 'EURUSD', 'GBP': 'GBPUSD', 'AUD': 'AUDUSD', 'NZD': 'NZDUSD',
        'JPY': 'USDJPY', 'CHF': 'USDCHF', 'CAD': 'USDCAD'}
DVEC = {'EUR': +1, 'GBP': +1, 'AUD': +1, 'NZD': +1, 'JPY': -1, 'CHF': -1, 'CAD': -1}

px = pd.read_parquet('data/fx_wide_m15.parquet').sort_index(); px.index = pd.to_datetime(px.index)
me = px.resample('1D').last().dropna(how='all').resample('ME').last(); me.index = me.index.tz_localize(None)
spot = pd.DataFrame(index=me.index)
for p in DIRECT: spot[p[:3]] = np.log(me[p]).diff()
for p, c in INV.items(): spot[c] = -np.log(me[p]).diff()
spot = spot[CCYS]
rates = pd.read_parquet('data/fx_short_rates.parquet'); rates.index = pd.to_datetime(rates.index)
r_me = rates.resample('ME').last()
carry = pd.DataFrame({c: r_me[c] - r_me['USD'] for c in CCYS}).reindex(me.index).ffill()

sp = pd.read_parquet('data/ftmo_specs.parquet').set_index('symbol'); px_now = me.iloc[-1]
def swap_pct(sym, side):
    r = sp.loc[sym]; raw = r['swap_long'] if side == 'long' else r['swap_short']
    if 'interest' in str(r['swap_mode']): return float(raw)
    price = r['price'] if r['price'] not in (0, None) else float(px_now[sym])
    return float(raw) * r['point'] / price * 364 * 100
swpL, swpS = {}, {}
for c in CCYS:
    pr = PAIR[c]
    if DVEC[c] == +1: swpL[c] = swap_pct(pr, 'long');  swpS[c] = swap_pct(pr, 'short')
    else:             swpL[c] = swap_pct(pr, 'short'); swpS[c] = swap_pct(pr, 'long')
fair_now = {c: rates[c].iloc[-1] - rates['USD'].iloc[-1] for c in CCYS}
mkL = np.array([fair_now[c] - swpL[c] for c in CCYS])      # markup per side (%/yr)
mkS = np.array([-fair_now[c] - swpS[c] for c in CCYS])
swL = np.array([swpL[c] for c in CCYS]); swS = np.array([swpS[c] for c in CCYS])

idx = spot.index; W = 24
def realized_net(w, i):   # net return of signed book w over month i+1 (spot + ACTUAL swap)
    s = spot.iloc[i + 1].values
    return float(np.sum(w * s + np.maximum(w, 0) * swL / 1200 + np.maximum(-w, 0) * swS / 1200))

books = {'EQ': [], 'CB': [], 'CA': []}
for i in range(W, len(idx) - 1):
    a = carry.iloc[i][CCYS].values / 1200.0                 # monthly carry alpha
    Sig = spot.iloc[i - W:i][CCYS].cov().values
    Sig = 0.5 * Sig + 0.5 * np.diag(np.diag(Sig))          # shrink for conditioning
    # EQ
    s = carry.iloc[i][CCYS]; L = s.nlargest(2).index; S = s.nsmallest(2).index
    weq = np.array([(0.25 if c in L else -0.25 if c in S else 0.0) for c in CCYS])
    # optimizer books
    wcb = optimize(a, Sig, cost_long=None, cost_short=None, gamma=6.0, leverage=1.0)
    wca = optimize(a, Sig, cost_long=mkL / 1200, cost_short=mkS / 1200, gamma=6.0, leverage=1.0)
    books['EQ'].append(realized_net(weq, i)); books['CB'].append(realized_net(wcb, i)); books['CA'].append(realized_net(wca, i))

print("=" * 60)
print(f"#036c CARRY optimizer ablation, net of REAL swap ({idx[W+1].date()} -> {idx[-1].date()}, n={len(books['EQ'])})")
for k in ['EQ', 'CB', 'CA']:
    r = pd.Series(books[k]); sh = r.mean() / r.std() * np.sqrt(12)
    print(f"  {k}: NET Sharpe {sh:+.2f}   {r.mean()*1200:+.2f}%/yr   hit {100*(r>0).mean():.0f}%")
print("\n(EQ = the -0.98 book; CB adds optimization; CA adds swap-awareness on top)")
