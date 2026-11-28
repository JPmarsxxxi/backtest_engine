"""#042d - cut turnover by CONVICTION, not by smoothing.

#042c cut turnover with longer windows + decay. That worked (32x -> 1x) but killed the signal
(sigma2 1.9 -> 1.5, bar is 5), because smoothing dilutes STRONG signals and weak ones alike.

The user's lever instead: trade only when the signal is strong. Flat below |z| = k. That is the
hump/threshold operator in part-2b (Ch.7) - "ignore changes below a threshold; reduces turnover but
creates a concentrated, bursty trade profile". Turnover falls because you are flat most of the
time, not because every position got mushier.

MEASUREMENT NOTE that decides whether this is read correctly: IC computed over ALL cells is
diluted by the flat ones - zeros add no covariance but still count in n, so sigma is understated.
So IC and sigma are computed over TRADED cells only ("when I take a position, am I right?"),
and the traded fraction is reported alongside so a high IC on 2% of bars is not mistaken for a
strong book.

Scored at LAG 2 throughout: #029f/g established real fills here arrive about a bar late.
"""
import os

import numpy as np
import pandas as pd

import x028d_math_candidates as B

idx, cols, mid, logp = B.idx, B.cols, B.mid, B.logp
CACHE = r"C:\Users\User\backtest_engine\backtest_engine2\data"
NBINS = 48


def poc_anchor(W, nbins=NBINS):
    f = os.path.join(CACHE, f"_poc_anchor_W{W}_{nbins}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    px = mid.values
    out = np.full_like(px, np.nan)
    for j in range(px.shape[1]):
        col = px[:, j]
        for i in range(W, len(col)):
            w = col[i - W:i]
            w = w[np.isfinite(w)]
            if len(w) < W // 2:
                continue
            lo, hi = w.min(), w.max()
            if hi <= lo:
                continue
            h, edges = np.histogram(w, bins=nbins, range=(lo, hi))
            top = np.flatnonzero(h == h.max())
            out[i, j] = np.mean((edges[top] + edges[top + 1]) / 2.0)
    a = pd.DataFrame(out, index=idx, columns=cols)
    a.to_parquet(f)
    return a


def zsig(W):
    dev = logp - np.log(poc_anchor(W))
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


def traded_ic(wn, lag=2):
    """IC over cells where a position was actually held."""
    a = wn.shift(lag).values.ravel()
    b = B.ret_neutral.values.ravel()
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-12)
    if m.sum() < 100:
        return np.nan, 0
    return np.corrcoef(a[m], b[m])[0, 1], int(m.sum())


print("\n" + "=" * 104)
print("#042d POC reversion - turnover by CONVICTION THRESHOLD (flat below |z| = k)")
print("=" * 104)
print(f'{"config":<22}{"traded%":>9}{"IC2(traded)":>12}{"sigma2":>8}'
      f'{"turn/d":>9}{"maxCorr":>9}{"vs":>7}  flag')
print("-" * 104)

for W in (48, 192):
    s = zsig(W)
    for k in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0):
        g = s.where(s.abs() > k, 0.0) if k > 0 else s
        wn = B.unit(g)
        ic2, n = traded_ic(wn, 2)
        sig = abs(ic2) * np.sqrt(n) if n else 0.0
        traded = float((wn.abs() > 1e-12).mean().mean())
        gg = wn.abs().sum(axis=1)
        wu = wn.div(gg.where(gg > 0), axis=0).fillna(0.0)
        turn = (wu - wu.shift(1)).abs().sum(axis=1).mean() * B.BARS_PER_DAY
        corrs = {kk: abs(B.pooled_corr(wn, b)) for kk, b in B.keeper_books.items()}
        mx = max(corrs, key=corrs.get)
        flag = []
        if turn <= 10:
            flag.append("<=10x")
        if sig >= 5:
            flag.append("REAL")
        print(f"W={W} k={k:<15.1f}{traded:>8.1%}{ic2:>12.4f}{sig:>8.1f}"
              f"{turn:>9.1f}{corrs[mx]:>9.2f}{mx:>7}  {' '.join(flag)}")
    print()

print("sigma2 = |IC lag2 on traded cells| * sqrt(traded cells); the log's 'real' bar is ~5.")
print("traded% = share of pair-bars carrying a position. A high IC on a tiny traded% is a")
print("  concentrated bet, not a strong book - part-2b's warning about the threshold operator.")
