# === Cell 4d — the exit bar ====================================================================
# 4c found a bug in MY comparison code, not the engine: for the "offline path" I filtered out the
# flat bars BEFORE diffing to find segment boundaries, which merges two same-side trades separated
# by a flat gap into one long hold ([+1,+1,0,0,+1,+1] -> one segment). That is why it showed 7,587
# trades against 15,708 and a flattering +6.87 bp. Segmenting BEFORE filtering (as in (C)) is right.
#
# Bar selection agrees 100% with the offline detector, and FTMO vs Binance pricing agrees. So one
# difference remains: WHICH BAR WE EXIT ON.
#   x044 offline: exit at px[i1]   - the last bar the episode condition holds
#   engine path : exit at px[i1+1] - the bar the weight actually returns to 0
# Test both on identical paths. If one bar flips the sign, the edge is knife-edge on exit timing,
# which is a fragility finding in itself.
import numpy as np, pandas as pd

av = feat[SYM].abs().values; sg = np.sign(feat[SYM].values)
hiv = hi_f[SYM].values; lov = lo_f[SYM].values
n = len(av); E, i = [], 0
while i < n:
    if np.isfinite(av[i]) and np.isfinite(hiv[i]) and av[i] >= hiv[i]:
        s0, k = sg[i], i
        while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lov[k+1]) \
                and av[k+1] >= lov[k+1] and sg[k+1] == s0:
            k += 1
        E.append((i, k, s0)); i = k + 1
    else:
        i += 1
print(f"episodes: {len(E):,}")

mid_v = prices[SYM].values
bid_v = j["bid"].values; ask_v = j["ask"].values

def run(exit_off, cross, label):
    r = []
    for i0, i1, s0 in E:
        e = i0 + 1
        x = i1 + exit_off
        if e >= x or x >= n:
            continue
        if cross:
            r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
        else:
            r.append((mid_v[x]/mid_v[e]-1)*1e4*s0)
    r = np.array(r)
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"  {label:<44}{r.mean():>9.3f}{t:>7.1f}{len(r):>9,}{np.mean(r>0):>8.1%}")
    return r

print(f"\n  {'pricing':<44}{'bp/trade':>9}{'t':>7}{'trades':>9}{'win%':>8}")
a = run(0, False, "exit at i1  (x044's bar), MID")
b = run(1, False, "exit at i1+1 (engine's bar), MID")
c = run(0, True,  "exit at i1  (x044's bar), CROSSED bid/ask")
d = run(1, True,  "exit at i1+1 (engine's bar), CROSSED")

print(f"\n  one extra bar at the exit costs: {a.mean()-b.mean():+.3f} bp/trade on mids")
print(f"  x044 sealed-half reported +1.07 bp crossed; full-year crossed here is {c.mean():+.3f}")

# what happens in the bar AFTER the episode ends?
post = []
for i0, i1, s0 in E:
    if i1 + 2 < n:
        post.append((mid_v[i1+1]/mid_v[i1]-1)*1e4*s0)
post = np.array(post)
print(f"\n  the single bar AFTER the episode condition fails: {post.mean():+.3f} bp "
      f"(t {post.mean()/(post.std()/np.sqrt(len(post))):+.1f}, n {len(post):,})")
print("  -> this is the bar the engine holds and x044 did not.")
