"""#036d REAL test of 1b (cost_aware_mpc, the fusion) on the carry book, net of real swap + turnover.

Head-to-head, identical realized net returns (spot + actual FTMO swap - FX spread on rebalancing):
  EQ   equal-weight long top-2 / short bottom-2 carry
  CA   static cost-aware optimizer (item 1, the +0.26 book from #036c)
  MPC  1b multi-period fusion: persistent carry forecast over H months, quadratic turnover penalty,
       per-side markup as holding cost, receding horizon.
Hypothesis: carry is a SLOW signal (low turnover) -> the dynamic/turnover machinery has little to do
-> MPC ~= CA. This test shows whether that's true, empirically.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
from backtest.alpha_pipeline import cost_aware, cost_aware_mpc as mpc

DIRECT = ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD']
INV = {'USDJPY': 'JPY', 'USDCHF': 'CHF', 'USDCAD': 'CAD'}
CCYS = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD']
PAIR = {'EUR': 'EURUSD', 'GBP': 'GBPUSD', 'AUD': 'AUDUSD', 'NZD': 'NZDUSD',
        'JPY': 'USDJPY', 'CHF': 'USDCHF', 'CAD': 'USDCAD'}
DVEC = {'EUR': +1, 'GBP': +1, 'AUD': +1, 'NZD': +1, 'JPY': -1, 'CHF': -1, 'CAD': -1}
SPREAD_RT = 0.5e-4      # ~0.5 bp round-trip FX spread charged on |Δw|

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
mkL = np.array([fair_now[c] - swpL[c] for c in CCYS])
mkS = np.array([-fair_now[c] - swpS[c] for c in CCYS])
swL = np.array([swpL[c] for c in CCYS]); swS = np.array([swpS[c] for c in CCYS])

idx = spot.index; W = 24; H = 6
def realized_net(w, wprev, i):
    s = spot.iloc[i + 1].values
    swap = np.maximum(w, 0) @ (swL / 1200) + np.maximum(-w, 0) @ (swS / 1200)
    turn = SPREAD_RT * np.abs(w - wprev).sum()
    return float(w @ s + swap - turn)

books = {'EQ': [], 'CA': [], 'MPC': []}
wprev = {'EQ': np.zeros(7), 'CA': np.zeros(7), 'MPC': np.zeros(7)}
for i in range(W, len(idx) - 1):
    Sig = spot.iloc[i - W:i][CCYS].cov().values
    Sig = 0.5 * Sig + 0.5 * np.diag(np.diag(Sig))
    a = carry.iloc[i][CCYS].values / 1200.0
    s = carry.iloc[i][CCYS]; L = s.nlargest(2).index; S = s.nsmallest(2).index
    weq = np.array([(0.25 if c in L else -0.25 if c in S else 0.0) for c in CCYS])
    wca = cost_aware.run(a, Sig, cost_long=mkL / 1200, cost_short=mkS / 1200, gamma=6.0, leverage=1.0)
    a_fore = np.tile(a, (H, 1))                                    # persistent carry forecast
    wmpc = mpc.run(a_fore, Sig, Lam=8.0 * Sig, cost_long=mkL / 1200, cost_short=mkS / 1200,
                   w_prev=wprev['MPC'], gamma=6.0, rho=0.02, leverage=1.0, dollar_neutral=True)
    for k, w in [('EQ', weq), ('CA', wca), ('MPC', wmpc)]:
        books[k].append(realized_net(w, wprev[k], i)); wprev[k] = w

print("=" * 62)
print(f"#036d 1b (MPC) on carry, net of real swap + {SPREAD_RT*1e4:.1f}bp turnover "
      f"({idx[W+1].date()}->{idx[-1].date()}, n={len(books['EQ'])}, H={H})")
for k in ['EQ', 'CA', 'MPC']:
    r = pd.Series(books[k]); sh = r.mean() / r.std() * np.sqrt(12)
    turn = np.mean([np.abs(np.diff([0] + books[k])).mean()])  # placeholder; report avg |ret|
    print(f"  {k:4s}: NET Sharpe {sh:+.2f}   {r.mean()*1200:+.2f}%/yr   hit {100*(r>0).mean():.0f}%")
print("\n(CA = static item-1 optimizer; MPC = 1b fusion. If ~equal, carry is too slow to show the dynamic gain.)")
