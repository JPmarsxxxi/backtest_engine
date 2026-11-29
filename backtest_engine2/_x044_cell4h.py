# === Cell 4h — is episode brevity predictable AT ENTRY? =======================================
# The brief episodes cost -0.62 bp (+0.190 -> -0.427). Their LENGTH is not knowable at entry, so it
# cannot be filtered directly - that is the survivorship trap from x043f. But how far above the band
# the signal sits AT THE TRIGGER is known at entry, and a signal that barely crosses is the one most
# likely to fall straight back.
#
# DECLARED, so this is not a search until something works: ONE predictor - excess = |sig| / hi at
# the trigger bar - and a fixed grid of five cutoffs. Nothing added afterwards.
# Priced lag=0 same-bar (enter px[i0], exit px[i1+1]), CROSSED, all 15,707 episodes.
import numpy as np, pandas as pd
mid_v = prices[SYM].values; bid_v = j["bid"].values; ask_v = j["ask"].values
av = feat[SYM].abs().values; hiv = hi_f[SYM].values; n = len(mid_v)

rows = []
for i0, i1, s0 in E:
    e, x = i0, i1 + 1
    if e >= x or x >= n: continue
    r = ((bid_v[x]/ask_v[e]-1)*1e4) if s0 > 0 else ((ask_v[x]/bid_v[e]-1)*-1e4)
    rows.append({"excess": av[i0]/hiv[i0] if np.isfinite(hiv[i0]) and hiv[i0] > 0 else np.nan,
                 "len": i1 - i0 + 1, "r": r})
T = pd.DataFrame(rows).dropna()
print(f"{len(T):,} episodes\n")

print("1. does entry strength predict LENGTH?")
T["q"] = pd.qcut(T.excess, 5, labels=False, duplicates="drop")
print(f"   {'excess quintile':<18}{'median excess':>14}{'median len':>12}{'% brief(<=2)':>14}{'n':>8}")
for q, g in T.groupby("q"):
    print(f"   q{int(q):<17}{g.excess.median():>14.3f}{g.len.median():>12.0f}"
          f"{np.mean(g.len <= 2):>13.1%}{len(g):>8,}")
print(f"   corr(excess, length) = {T.excess.corr(T.len):+.4f}")

print("\n2. does it predict P&L?")
print(f"   {'excess quintile':<18}{'bp/trade':>10}{'t':>7}{'win%':>8}{'n':>8}")
for q, g in T.groupby("q"):
    print(f"   q{int(q):<17}{g.r.mean():>10.3f}"
          f"{g.r.mean()/(g.r.std()/np.sqrt(len(g))):>7.1f}{np.mean(g.r>0):>8.1%}{len(g):>8,}")

print("\n3. gating on it - DECLARED grid, five cutoffs, nothing added")
print(f"   {'keep excess >=':<18}{'kept':>8}{'bp/trade':>10}{'t':>7}{'win%':>8}{'drop10':>9}")
for cut in (1.0, 1.1, 1.25, 1.5, 2.0):
    g = T[T.excess >= cut]
    if len(g) < 100: continue
    print(f"   {cut:<18.2f}{len(g):>8,}{g.r.mean():>10.3f}"
          f"{g.r.mean()/(g.r.std()/np.sqrt(len(g))):>7.1f}{np.mean(g.r>0):>8.1%}"
          f"{np.sort(g.r.values)[:-10].mean():>9.3f}")
print(f"\n   ungated baseline: {T.r.mean():+.3f} bp, t {T.r.mean()/(T.r.std()/np.sqrt(len(T))):+.1f}")
print(f"   noise floor for a 5-cutoff search: expected max |t| ~1.79 under pure noise")
