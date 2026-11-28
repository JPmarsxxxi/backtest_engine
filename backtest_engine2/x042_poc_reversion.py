"""#042 candidate screen - POC (Point of Control) reversion vs the existing pool.

ORIGIN. The EURUSD level-defence EDA found that price clusters at a single level far more than a
volatility-preserving null allows (US500 1.91x, 88.6% of days beyond the null's own 95th pct), and
that this survives a centrality control. But the level is only special CONTEMPORANEOUSLY - carried
into the next half-session it draws 0.88-1.37 touches, i.e. nothing. A fixed level is an
observation, not a signal.

The user's fix: update the anchor CONTINUOUSLY, so the reversion target tracks where price is
actually sitting rather than where it sat once.

THE FORK THAT DECIDES WHETHER THIS IS WORTH ANYTHING:
  - anchor on the rolling MEAN -> that is S2/M1_ou/M2_varratio/M7 already. #028d showed 11 such
    methods collapse onto ONE reversion signal. Building it again is the twelfth costume.
  - anchor on the rolling MODE - the price where most TIME was spent - is a different statistic
    whenever the window is lopsided. That is Market Profile's Point of Control (Steidlmayer, CBOT).
    It is also NOT a mean, which lenses/statistician.md bans on the evidence of this log.

So this screens a POC-anchored deviation against the pool, using #028d's own harness so the
comparison is like-for-like. Screening rule from #028d: judge on MAX corr to the WHOLE pool, not
corr to one member - real-and-unique-vs-one-alpha can still be redundant vs the batch.

Reports IC lag1/lag2, sigma, turnover, and max |corr| to {#027, S2, S4, S7, S8}. Nothing here is
a tradability claim; it is a uniqueness screen that runs BEFORE any cost work.
"""
import numpy as np
import pandas as pd

import x028d_math_candidates as B   # executes the harness: data, keepers, helpers

idx, cols, mid, logp = B.idx, B.cols, B.mid, B.logp


def poc(W, nbins=24):
    """Rolling Point of Control: within a trailing window of W bars, the price level where the
    most TIME was spent (mode of the price distribution), returned as a log-price.

    Implemented as a binned mode: split the window's range into nbins buckets, take the centre of
    the fullest bucket. Binning is what makes it a mode rather than a mean - a raw argmax over
    continuous prices would almost never repeat.
    """
    lp = logp.values
    out = np.full_like(lp, np.nan)
    for j in range(lp.shape[1]):
        col = lp[:, j]
        for i in range(W, len(col)):
            w = col[i - W:i]
            w = w[np.isfinite(w)]
            if len(w) < W // 2:
                continue
            lo, hi = w.min(), w.max()
            if not np.isfinite(lo) or hi <= lo:
                continue
            h, edges = np.histogram(w, bins=nbins, range=(lo, hi))
            k = int(np.argmax(h))
            out[i, j] = (edges[k] + edges[k + 1]) / 2.0
    return pd.DataFrame(out, index=idx, columns=cols)


def POC_rev(W=48, nbins=24):
    """Fade the deviation of price from its rolling POC, scaled by local vol."""
    anchor = poc(W, nbins)
    dev = logp - anchor
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


def MEAN_rev(W=48):
    """Deliberate REDUNDANCY CONTROL: the same construction anchored on the rolling MEAN.
    If POC_rev and MEAN_rev score the same against the pool, the mode adds nothing and the
    answer is 'twelfth costume'."""
    dev = logp - logp.rolling(W, min_periods=W // 2).mean()
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


CANDS = {
    "POC_rev_24": lambda: POC_rev(24),
    "POC_rev_48": lambda: POC_rev(48),
    "POC_rev_96": lambda: POC_rev(96),
    "MEANrev_48": lambda: MEAN_rev(48),      # control, expected redundant
}

print("\n" + "=" * 92)
print("#042 POC-reversion uniqueness screen  (harness: x028d, same data, same pool)")
print("=" * 92)
hdr = (f'{"candidate":13} {"IC1":>8} {"IC2":>8} {"sigma":>6} {"turn/d":>7} '
       f'{"maxCorrPool":>12} {"vs":>7}  verdict')
print(hdr)
print("-" * len(hdr))

books = {}
for name, fn in CANDS.items():
    wn = B.unit(fn())
    books[name] = wn
    ic1, n = B.ic_lag(wn, 1)
    ic2, _ = B.ic_lag(wn, 2)
    sig = abs(ic1) * np.sqrt(n) if n else 0.0
    g = wn.abs().sum(axis=1)
    wu = wn.div(g.where(g > 0), axis=0).fillna(0.0)
    turn = (wu - wu.shift(1)).abs().sum(axis=1).mean() * B.BARS_PER_DAY
    corrs = {k: abs(B.pooled_corr(wn, b)) for k, b in B.keeper_books.items()}
    mx = max(corrs, key=corrs.get)
    real = sig > 5
    uniq = corrs[mx] < 0.30
    verdict = "KEEP" if (real and uniq) else ("redundant" if real else "weak")
    print(f"{name:13} {ic1:+8.4f} {ic2:+8.4f} {sig:6.1f} {turn:7.1f} "
          f"{corrs[mx]:12.2f} {mx:>7}  {verdict}")

print("\n--- the question this screen exists to answer ---")
pm = abs(B.pooled_corr(books["POC_rev_48"], books["MEANrev_48"]))
print(f"corr(POC_rev_48, MEANrev_48) = {pm:.3f}")
print("  high  -> the mode anchor IS the mean anchor; twelfth costume, stop here.")
print("  low   -> the anchor choice genuinely changes the signal.")

print("\n--- full corr matrix vs each pool member ---")
print(f'{"candidate":13}' + "".join(f"{k:>9}" for k in B.keeper_books))
for name, wn in books.items():
    print(f"{name:13}" + "".join(f"{abs(B.pooled_corr(wn, b)):>9.2f}"
                                 for b in B.keeper_books.values()))
