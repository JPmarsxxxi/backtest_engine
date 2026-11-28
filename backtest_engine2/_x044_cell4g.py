# === Cell 4g — the lag=0 (same-bar) convention, end to end =====================================
# lag=1 (what the engine ran): the minute's flow total is not usable until the NEXT bar.
#   enter px[i0+1], exit px[i1+2].
# lag=0 (untested): the minute's flow total is complete at that minute's close, and the panel price
#   IS that minute's close, so acting on it at the same close is fair.
#   enter px[i0],   exit px[i1+1].
# Both are internally consistent. x044's enter px[i0+1] / exit px[i1] is neither.
# Priced CROSSED (buy ask, sell bid) on FTMO, on the SAME episode set for every row so nothing
# moves between them except the convention.
import numpy as np, pandas as pd
mid_v = prices[SYM].values; bid_v = j["bid"].values; ask_v = j["ask"].values; n = len(mid_v)

def price(entry_off, exit_off, label, cohort=None):
    r = []
    for idx_e, (i0, i1, s0) in enumerate(E):
        e, x = i0 + entry_off, i1 + exit_off
        if e >= x or x >= n or e >= n:
            continue
        if cohort is not None and idx_e not in cohort:
            continue
        r.append(((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4))
    r = np.array(r)
    t = r.mean()/(r.std()/np.sqrt(len(r)))
    print(f"  {label:<44}{r.mean():>9.3f}{t:>7.1f}{len(r):>9,}{np.mean(r>0):>8.1%}"
          f"{np.sort(r)[:-10].mean():>10.3f}")
    return r

print(f"  {'convention':<44}{'bp/trade':>9}{'t':>7}{'trades':>9}{'win%':>8}{'drop10':>10}")
print("-"*88)
r_x044 = price(1, 0, "x044: enter i0+1, exit i1  (UNREACHABLE)")
r_lag0 = price(0, 1, "lag=0 same-bar: enter i0,   exit i1+1")
r_lag1 = price(1, 2, "lag=1 next-bar: enter i0+1, exit i1+2  (engine)")

# same cohort for all three, to remove the sample-composition confound
coh = {k for k, (i0, i1, s0) in enumerate(E) if i0+1 < i1 and i1+2 < n and i0 < n}
print(f"\n  SAME COHORT ({len(coh):,} episodes where every convention is defined):")
price(1, 0, "x044: enter i0+1, exit i1", coh)
price(0, 1, "lag=0 same-bar: enter i0,   exit i1+1", coh)
price(1, 2, "lag=1 next-bar: enter i0+1, exit i1+2", coh)

print(f"\n  decomposition of the x044 -> lag=1 gap:")
print(f"    exit bar effect (same cohort)  : see rows above")
print(f"    extra brief episodes           : lag=1 has {len(r_lag1)-len(r_x044):,} trades x044 could not price")
