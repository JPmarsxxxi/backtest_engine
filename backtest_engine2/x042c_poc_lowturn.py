"""#042c - POC reversion at LOW TURNOVER (target <= 10x/day, down from 32x).

At 32x/day turnover a ~0.07bp-per-bar edge is hopeless: you pay the spread 32 times a day to
collect it. Three levers, applied on top of the same anchor:

  1. WINDOW  - a longer trailing window makes the anchor, and therefore the signal, move slower.
  2. DECAY   - the Ch.5 refine-loop lever from part-2a: blend today's signal with prior bars.
               Cuts turnover and stabilises without changing what the signal MEANS.
  3. BAND    - a no-trade band: leave the position alone unless the target moved more than b.
               #029h found band and gate attack DIFFERENT turnover sources, so they stack.

Reports IC at lag1 AND lag2. Lag2 is the honest one here - #029f/g established that real fills on
this venue arrive about a bar late, and that the lag1-vs-lag2 gap IS the verdict for a fast signal.

Nothing here is costed yet; this is still a signal-shape screen.
"""
import numpy as np
import pandas as pd

import x028d_math_candidates as B

idx, cols, mid, logp = B.idx, B.cols, B.mid, B.logp
NBINS = 48


def poc_anchor(W, nbins=NBINS):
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
    return pd.DataFrame(out, index=idx, columns=cols)


def raw_signal(anchor, W):
    dev = logp - np.log(anchor)
    sd = dev.rolling(W, min_periods=W // 2).std().replace(0, np.nan)
    return (-(dev / sd)).clip(-8, 8)


def apply_band(w, b):
    """Hold the previous position unless the target moved more than b (in weight units)."""
    v = w.values
    out = np.zeros_like(v)
    prev = np.zeros(v.shape[1])
    for i in range(v.shape[0]):
        tgt = v[i]
        keep = np.abs(tgt - prev) <= b
        newp = np.where(keep, prev, tgt)
        newp = np.where(np.isfinite(newp), newp, 0.0)
        out[i] = newp
        prev = newp
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def score(wn, label):
    ic1, n = B.ic_lag(wn, 1)
    ic2, _ = B.ic_lag(wn, 2)
    sig = abs(ic2) * np.sqrt(n) if n else 0.0        # judge on the REALISTIC lag
    g = wn.abs().sum(axis=1)
    wu = wn.div(g.where(g > 0), axis=0).fillna(0.0)
    turn = (wu - wu.shift(1)).abs().sum(axis=1).mean() * B.BARS_PER_DAY
    corrs = {k: abs(B.pooled_corr(wn, b)) for k, b in B.keeper_books.items()}
    mx = max(corrs, key=corrs.get)
    flag = "<=10x" if turn <= 10 else ""
    print(f"{label:<26}{ic1:+9.4f}{ic2:+9.4f}{sig:8.1f}{turn:9.1f}{corrs[mx]:9.2f}{mx:>6}  {flag}")
    return turn, ic2, sig


print("\n" + "=" * 96)
print("#042c POC reversion - turnover reduction sweep   (target <= 10x/day)")
print("=" * 96)
print(f'{"config":<26}{"IC lag1":>9}{"IC lag2":>9}{"sigma2":>8}{"turn/d":>9}{"maxCorr":>9}{"vs":>6}')
print("-" * 96)

anchors = {}
for W in (48, 192, 384):
    anchors[W] = poc_anchor(W)

# 1. window alone
for W in (48, 192, 384):
    score(B.unit(raw_signal(anchors[W], W)), f"W={W} raw")

# 2. window + decay
print()
for W in (192, 384):
    s = raw_signal(anchors[W], W)
    for hl in (8, 24, 48):
        sm = s.ewm(halflife=hl, min_periods=hl).mean()
        score(B.unit(sm), f"W={W} decay hl={hl}")

# 3. window + decay + band
print()
for W in (192, 384):
    s = raw_signal(anchors[W], W)
    for hl in (24, 48):
        sm = B.unit(s.ewm(halflife=hl, min_periods=hl).mean())
        for band in (0.02, 0.05):
            score(B.unit(apply_band(sm, band)), f"W={W} hl={hl} band={band}")

print("\nsigma2 = |IC lag2| * sqrt(n); the log's 'real' bar is ~5.")
print("Judged on LAG 2 because #029f/g showed real fills here land about a bar late.")
