# === Cell 4e — how many bars of look-ahead were in the exit? ===================================
# Timing, carefully:
#   the episode condition holds at bars i0..i1 (evaluated on raw[i]) and fails at raw[i1+1].
#   the strategy at bar t sees raw[t-1] (FieldSpec lag=1).
#     t = i0+1 : sees raw[i0]   >= hi        -> ENTER, fills at px[i0+1]
#     t = i1+1 : sees raw[i1]   still holds  -> still in
#     t = i1+2 : sees raw[i1+1] fails        -> EXIT, fills at px[i1+2]
#   so the earliest IMPLEMENTABLE exit price is px[i1+2].
#   x044's pre-registered test priced the exit at px[i1] -> TWO bars of look-ahead.
import numpy as np, pandas as pd
mid_v = prices[SYM].values; bid_v = j["bid"].values; ask_v = j["ask"].values
n = len(mid_v)

def run(off, cross, label):
    r = []
    for i0, i1, s0 in E:
        e, x = i0 + 1, i1 + off
        if e >= x or x >= n: continue
        r.append((((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
                 if cross else (mid_v[x]/mid_v[e]-1)*1e4*s0)
    r = np.array(r)
    print(f"  {label:<46}{r.mean():>9.3f}{r.mean()/(r.std()/np.sqrt(len(r))):>7.1f}"
          f"{len(r):>9,}{np.mean(r>0):>8.1%}")
    return r

print(f"  {'exit bar':<46}{'bp/trade':>9}{'t':>7}{'trades':>9}{'win%':>8}")
for off in (0, 1, 2, 3):
    tag = {0: "i1   (x044 used this - 2 bars of look-ahead)",
           1: "i1+1 (1 bar of look-ahead)",
           2: "i1+2 (EARLIEST IMPLEMENTABLE)",
           3: "i1+3 (one bar late)"}[off]
    run(off, True, tag)

print("\n  bar-by-bar decay after the episode condition fails (mid, signed with the trade):")
for k in range(0, 5):
    v = np.array([(mid_v[i1+k+1]/mid_v[i1+k]-1)*1e4*s0 for i0, i1, s0 in E if i1+k+1 < n])
    print(f"    bar i1+{k} -> i1+{k+1}: {v.mean():+7.3f} bp   "
          f"t {v.mean()/(v.std()/np.sqrt(len(v))):+6.1f}")
