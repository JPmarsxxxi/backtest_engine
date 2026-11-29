"""#063 - the nine-year test RERUN on data-hygiene-corrected prices.

x060 ran 2018-2026 on raw Binance `close` (trade prints) and got 7 of 9 years negative. The price
type table permits trade prints for signal returns only "with bounce awareness", and I had none.
x062 built the correction from the doc's identity  p = m + c*b  ->  m = p - c*b  and showed it gives
the cleanest series of five tested (+0.0049 one-min autocorrelation vs +0.21 for VWAP), then I
ARGUED from its size that it could not matter instead of running it. This runs it.

BOTH price series in the SAME harness, so the DIFFERENCE is the measurement. Absolute levels here
are hand-rolled and will not match the engine exactly; the raw-close column is the control.

  c  Roll half-spread, measured per year on that year's closes (falls back to the FTMO 0.0662 if
     Roll finds no bounce, and says so)
  b  sign/scale of the minute's flow imbalance - the side the print landed on
Thresholds are precomputed vectorised; x062's section 3 hung because it recomputed a quantile over
a million rows inside the episode loop.
"""
import numpy as np, pandas as pd, glob, os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import data_hygiene as dh

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
H, HALF_FTMO = 60, 0.0662
ALL = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
        if os.path.getsize(x) > 2000]
       + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
          if os.path.getsize(x) > 2000])

def load(y0, y1):
    keep = [x for x in ALL if x.split(os.sep)[-1][:4].isdigit()
            and y0 <= int(x.split(os.sep)[-1][:4]) <= y1]
    if not keep: return None
    d = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                   for x in keep]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    return d[(d.buy_vol + d.sell_vol) > 0]

print(f"{'year':<7}{'trades':>8}{'raw close':>12}{'corrected':>12}{'diff':>9}"
      f"{'c bp':>8}{'corr@entry':>12}")
print("-"*68)
out = []
for yr in range(2018, 2027):
    d = load(yr-1, yr)
    if d is None or len(d) < 200_000: continue
    n = len(d)
    close = d.close.values
    sv = (d.buy_vol - d.sell_vol).values
    tv = (d.buy_vol + d.sell_vol).values
    imb_1m = np.divide(sv, tv, out=np.zeros(n), where=tv > 0)

    c = dh.roll_effective_spread(pd.Series(close))
    fb = ""
    if not np.isfinite(c):
        c, fb = HALF_FTMO, " (fallback)"
    m_corr = close * (1 - c / 1e4 * imb_1m)              # m = p - c*b, b scaled by imbalance

    sig = (pd.Series(sv).rolling(5, min_periods=5).sum().values /
           pd.Series(tv).rolling(5, min_periods=5).sum().values)
    a_, s_ = np.abs(sig), np.sign(sig)
    # thresholds: expanding, prior days only, computed ONCE (x062 recomputed inside the loop)
    dcode = pd.factorize(pd.DatetimeIndex(d.index).floor("D"))[0]
    hi = np.full(n, np.nan); lo = np.full(n, np.nan)
    order = np.sort(a_[np.isfinite(a_)])
    for dd in range(30, dcode.max()+1):
        pr = a_[dcode < dd]; pr = pr[np.isfinite(pr)]
        if len(pr) < 1000: continue
        sel = dcode == dd
        hi[sel] = np.quantile(pr, .90); lo[sel] = np.quantile(pr, .60)

    yr_mask = np.asarray(pd.DatetimeIndex(d.index).year == yr)
    E, i = [], 0
    while i < n:
        if np.isfinite(a_[i]) and np.isfinite(hi[i]) and a_[i] >= hi[i]:
            sg0, k = s_[i], i
            while k+1 < n and np.isfinite(a_[k+1]) and np.isfinite(lo[k+1]) \
                    and a_[k+1] >= lo[k+1] and s_[k+1] == sg0:
                k += 1
            if yr_mask[i]: E.append((i, sg0))
            i = k+1
        else: i += 1
    if len(E) < 100: continue

    res = {}
    for lab, px in (("raw", close), ("corr", m_corr)):
        r = np.array([(px[i0+1+H]/px[i0+1]-1)*1e4*sg0 for i0, sg0 in E if i0+1+H < n])
        res[lab] = r.mean()
    ent = np.array([(m_corr[i0+1]/close[i0+1]-1)*1e4 for i0, _ in E if i0+1 < n])
    out.append((yr, len(E), res["raw"], res["corr"]))
    print(f"{yr:<7}{len(E):>8,}{res['raw']:>12.3f}{res['corr']:>12.3f}"
          f"{res['corr']-res['raw']:>9.3f}{c:>8.3f}{ent.mean():>12.4f}{fb}")
    del d, close, m_corr, sig, a_, s_, hi, lo

o = pd.DataFrame(out, columns=["year", "n", "raw", "corr"])
print("-"*68)
print(f"{'ALL':<7}{o.n.sum():>8,}{o.raw.mean():>12.3f}{o.corr.mean():>12.3f}"
      f"{(o.corr-o.raw).mean():>9.3f}")
print(f"\nyears positive: raw {(o.raw>0).sum()} of {len(o)}   corrected {(o.corr>0).sum()} of {len(o)}")
print("gross of costs in both columns - the control is the raw column, not an engine run.")
