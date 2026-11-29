"""#036b Cost-gate: does the carry book survive REAL FTMO swap? (cheap gate BEFORE the engine notebook)

Model: net = gross - broker MARKUP (per leg). The broker gives you less carry than fair; estimate the
markup from the measured snapshot (fair carry from rates on the snapshot date  vs  actual measured swap),
then apply it as a constant drag on top of the TIME-VARYING fair carry. This uses real time-varying rates
(2019-26) + the snapshot-measured markup -- more honest than freezing today's swap across the whole window.

  markup_side = fair_carry_snapshot(side) - actual_swap_snapshot(side)      (>=0 = broker's cut)
  net_long_X  = spot_X + (fair_carry_X      - markup_long_X )/1200
  net_short_X = -spot_X + (-fair_carry_X     - markup_short_X)/1200
"""
import numpy as np
import pandas as pd

DIRECT = ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD']
INV = {'USDJPY': 'JPY', 'USDCHF': 'CHF', 'USDCAD': 'CAD'}
CCYS = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD']
PAIR = {'EUR': 'EURUSD', 'GBP': 'GBPUSD', 'AUD': 'AUDUSD', 'NZD': 'NZDUSD',
        'JPY': 'USDJPY', 'CHF': 'USDCHF', 'CAD': 'USDCAD'}
DVEC = {'EUR': +1, 'GBP': +1, 'AUD': +1, 'NZD': +1, 'JPY': -1, 'CHF': -1, 'CAD': -1}

# ---- FX month-end spot returns (long X vs USD) ----
px = pd.read_parquet('data/fx_wide_m15.parquet').sort_index()
px.index = pd.to_datetime(px.index)
me = px.resample('1D').last().dropna(how='all').resample('ME').last()
me.index = me.index.tz_localize(None)
spot = pd.DataFrame(index=me.index)
for p in DIRECT:
    spot[p[:3]] = np.log(me[p]).diff()
for p, c in INV.items():
    spot[c] = -np.log(me[p]).diff()
spot = spot[CCYS]

# ---- time-varying fair carry ----
rates = pd.read_parquet('data/fx_short_rates.parquet'); rates.index = pd.to_datetime(rates.index)
r_me = rates.resample('ME').last()
carry = pd.DataFrame({c: r_me[c] - r_me['USD'] for c in CCYS}).reindex(me.index).ffill()

# ---- decode measured per-side swap (annual %) from ftmo_specs ----
sp = pd.read_parquet('data/ftmo_specs.parquet').set_index('symbol')
px_now = me.iloc[-1]                                             # last month-end price per pair (specs price=0 for some)
def swap_pct(sym, side):
    r = sp.loc[sym]
    raw = r['swap_long'] if side == 'long' else r['swap_short']
    if 'interest' in str(r['swap_mode']):
        return float(raw)
    price = r['price'] if r['price'] not in (0, None) else float(px_now[sym])
    return float(raw) * r['point'] / price * 364 * 100          # points-mode annual %

# swap earned when LONG / SHORT currency X vs USD (map through the FTMO pair + direction)
swap_long_X, swap_short_X = {}, {}
for c in CCYS:
    pr = PAIR[c]
    if DVEC[c] == +1:      # X/USD: long X = long pair, short X = short pair
        swap_long_X[c] = swap_pct(pr, 'long');  swap_short_X[c] = swap_pct(pr, 'short')
    else:                  # USD/X: long X = short pair, short X = long pair
        swap_long_X[c] = swap_pct(pr, 'short'); swap_short_X[c] = swap_pct(pr, 'long')

# ---- markup from snapshot: fair carry (latest rates) vs actual measured swap ----
fair_now = {c: (rates[c].iloc[-1] - rates['USD'].iloc[-1]) for c in CCYS}
mk_long = {c: fair_now[c] - swap_long_X[c] for c in CCYS}          # long X: fair (rate_X-USD) vs actual
mk_short = {c: (-fair_now[c]) - swap_short_X[c] for c in CCYS}     # short X: fair (-(rate_X-USD)) vs actual
print("per-ccy markup (%/yr, broker's cut vs fair carry):  long / short")
for c in CCYS:
    print(f"  {c}: fair_now {fair_now[c]:+.2f}  swap_long {swap_long_X[c]:+.2f} swap_short {swap_short_X[c]:+.2f}"
          f"  -> markup L {mk_long[c]:+.2f} / S {mk_short[c]:+.2f}")

# ---- portfolios: long top-2 / short bottom-2 by carry ----
def run(k=2):
    g, n = {}, {}
    idx = spot.index
    for i in range(len(idx) - 1):
        s = carry.iloc[i].dropna()
        if len(s) < 2 * k:
            continue
        L = s.nlargest(k).index; S = s.nsmallest(k).index
        sp1 = spot.iloc[i + 1]; cr = carry.iloc[i]
        # GROSS total (fair carry)
        gl = np.mean([sp1[c] + cr[c] / 1200 for c in L])
        gs = np.mean([-sp1[c] - cr[c] / 1200 for c in S])
        g[idx[i + 1]] = gl + gs
        # NET (fair carry minus snapshot markup)
        nl = np.mean([sp1[c] + (cr[c] - mk_long[c]) / 1200 for c in L])
        ns = np.mean([-sp1[c] + (-cr[c] - mk_short[c]) / 1200 for c in S])
        n[idx[i + 1]] = nl + ns
    return pd.Series(g), pd.Series(n)

g, n = run()
def stat(x): return x.mean() / x.std() * np.sqrt(12), x.mean() * 1200
gs, gy = stat(g); ns, ny = stat(n)
print("\n" + "=" * 58)
print("CARRY BOOK  (long top-2 / short bottom-2, monthly)")
print(f"  GROSS (fair carry):  Sharpe {gs:+.2f}   {gy:+.2f}%/yr")
print(f"  NET  (real FTMO swap): Sharpe {ns:+.2f}   {ny:+.2f}%/yr")
byN = n.groupby(n.index.year).apply(lambda x: x.mean()/x.std()*np.sqrt(12) if x.std()>0 else np.nan)
print("  NET Sharpe by year:", "  ".join(f"{y}:{v:+.2f}" for y, v in byN.items()))
print(f"  NET positive years: {(byN>0).sum()}/{byN.notna().sum()}")
print("\nVERDICT:", "SURVIVES swap -> worth the engine notebook" if ns > 0.3
      else "swap-KILLED -> park, do not open engine notebook")
