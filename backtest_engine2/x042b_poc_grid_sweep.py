"""#042b - does the POC's GRID RESOLUTION explain the redundancy verdict?

#042 screened a POC-anchored reversion and called it redundant (0.71 vs S8, and 0.815 correlated
with the same construction anchored on the MEAN). But that POC binned each window's range into
just 24 buckets. With a grid that coarse the 'most-visited bucket' is dragged toward the bulk of
the distribution, which is roughly where the mean sits - so the test may have been rigged to agree
with the mean version by construction.

The EDA that motivated the idea used a TICK-level grid (1e-5 on EURUSD) over ~1400 observations a
day. That is a genuinely different statistic from a 24-bin mode.

So: sweep the grid from coarse to tick-level and watch two numbers.
  corr(POC, MEANrev) - if it falls as the grid sharpens, coarseness WAS the problem.
  maxCorrPool        - whether a sharper grid escapes S8.

HONEST LIMIT, stated up front: this panel is M15, so a W-bar window holds only W observations. At
tick level most of them are unique and the mode becomes ill-defined - which is itself a finding
about whether this idea is even computable at this frequency. Ties are resolved by averaging all
tied bin centres, never by argmax, which would bias toward the lower price.
"""
import numpy as np
import pandas as pd

import x028d_math_candidates as B

idx, cols, mid, logp = B.idx, B.cols, B.mid, B.logp

# per-pair tick: JPY crosses quote to 3dp, everything else to 5dp
TICK = {c: (1e-3 if c.endswith("JPY") else 1e-5) for c in cols}


def poc_anchor(W, nbins=None):
    """Rolling most-visited price. nbins=None -> TICK-level grid (a true mode).
    Otherwise the window's range is split into nbins buckets."""
    px = mid.values
    out = np.full_like(px, np.nan)
    ticks = np.array([TICK[c] for c in cols])
    for j in range(px.shape[1]):
        col = px[:, j]
        tk = ticks[j]
        for i in range(W, len(col)):
            w = col[i - W:i]
            w = w[np.isfinite(w)]
            if len(w) < W // 2:
                continue
            if nbins is None:
                k = np.round(w / tk).astype(np.int64)
                k0 = k.min()
                cnt = np.bincount(k - k0)
                top = np.flatnonzero(cnt == cnt.max())          # all tied levels
                out[i, j] = (top.mean() + k0) * tk              # average, no argmax bias
            else:
                lo, hi = w.min(), w.max()
                if hi <= lo:
                    continue
                h, edges = np.histogram(w, bins=nbins, range=(lo, hi))
                top = np.flatnonzero(h == h.max())
                out[i, j] = np.mean((edges[top] + edges[top + 1]) / 2.0)
    return pd.DataFrame(out, index=idx, columns=cols)


def rev_from_anchor(anchor_px, W):
    dev = logp - np.log(anchor_px)
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


def MEAN_rev(W):
    dev = logp - logp.rolling(W, min_periods=W // 2).mean()
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


W = 48
mean_book = B.unit(MEAN_rev(W))

print("\n" + "=" * 96)
print(f"#042b GRID SWEEP  (W={W} M15 bars = {W/4:.0f}h window, so {W} observations per window)")
print("=" * 96)
hdr = (f'{"grid":<16} {"IC1":>8} {"sigma":>7} {"turn/d":>7} {"corr vs MEANrev":>16} '
       f'{"maxCorrPool":>12} {"vs":>6}  verdict')
print(hdr)
print("-" * len(hdr))

GRIDS = [("24 bins (as #042)", 24), ("48 bins", 48), ("96 bins", 96),
         ("192 bins", 192), ("TICK level", None)]

for label, nb in GRIDS:
    a = poc_anchor(W, nb)
    wn = B.unit(rev_from_anchor(a, W))
    ic1, n = B.ic_lag(wn, 1)
    sig = abs(ic1) * np.sqrt(n) if n else 0.0
    g = wn.abs().sum(axis=1)
    wu = wn.div(g.where(g > 0), axis=0).fillna(0.0)
    turn = (wu - wu.shift(1)).abs().sum(axis=1).mean() * B.BARS_PER_DAY
    cm = abs(B.pooled_corr(wn, mean_book))
    corrs = {k: abs(B.pooled_corr(wn, b)) for k, b in B.keeper_books.items()}
    mx = max(corrs, key=corrs.get)
    verdict = ("KEEP" if (sig > 5 and corrs[mx] < 0.30)
               else ("redundant" if sig > 5 else "weak"))
    print(f"{label:<16} {ic1:+8.4f} {sig:7.1f} {turn:7.1f} {cm:16.3f} "
          f"{corrs[mx]:12.2f} {mx:>6}  {verdict}")

print("\nreading it:")
print("  corr vs MEANrev FALLING as the grid sharpens -> #042's coarse binning caused the overlap")
print("  corr vs MEANrev FLAT                        -> the anchor choice never mattered")
print("  sigma collapsing at fine grids              -> the mode is ill-defined at 48 observations")
