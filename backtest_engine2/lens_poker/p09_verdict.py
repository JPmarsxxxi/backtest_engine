"""Poker lens: does ANY seat clear the bar, and are soft and cheap disjoint?

Three questions, all decisive for the frozen TAP corner (majors, 12-15 UTC):

  1. Across all 96 cells, is softness related to cheapness? If soft cells are expensive
     cells, there is no seat that is both, and FX intraday closes for this account.
  2. In the green seats, how much capture does the measured predictability actually
     deliver, against the ~15-18% the rake demands?
  3. Is the "softness" of the wide hours real, or is it bid-ask bounce? Bounce scales
     with the spread, so if AC1 tracks the half-spread the softness is manufactured.
"""
import numpy as np
import pandas as pd
from scipy import stats

m = pd.read_csv("lens_poker/p08_cross.csv")
raw = pd.read_csv("lens_poker/p08_soft_vs_cheap.csv")
spr = raw[raw.sampling == "spread"][["pair", "hour", "half_bp"]]
m = m.merge(spr, on=["pair", "hour"], how="left")
m["se_ac1"] = 1.0 / np.sqrt(m.n)
m["t_ac1"] = m.ac1 / m.se_ac1

print(f"cells: {len(m)}   pairs: {m.pair.nunique()}")

# --- 1. soft vs cheap ---------------------------------------------------------
r_s, p_s = stats.spearmanr(np.log(m.capture), m.soft)
r_a, p_a = stats.spearmanr(np.log(m.capture), m.ac1.abs())
print("\n=== 1. is the soft seat also the cheap seat? ===")
print(f"  spearman( log capture-requirement , |VR-1| )  = {r_s:+.3f}  (p={p_s:.4f})")
print(f"  spearman( log capture-requirement , |AC1|  )  = {r_a:+.3f}  (p={p_a:.4f})")
print("  positive => the departures from efficiency live where the rake is unpayable")

q = m.assign(band=pd.qcut(m.capture, 4, labels=["cheapest", "cheap", "dear", "dearest"]))
print()
print(q.groupby("band", observed=True)
       .agg(n=("soft", "size"), med_capture=("capture", "median"),
            med_soft=("soft", "median"), med_absAC1=("ac1", lambda x: x.abs().median()))
       .round(4).to_string())

# --- 2. the green seats: what is actually on offer ----------------------------
print("\n=== 2. the frozen corner: majors, 12-15 UTC ===")
g = m[(m.hour.between(12, 15)) & (m.pair.isin(["EURUSD", "GBPUSD", "USDJPY"]))].copy()
# a linear rule on an AR(1) with coefficient rho captures ~|rho| of a sigma per trade
g["capture_offered_pct"] = g.ac1.abs() * 100
g["shortfall_x"] = g.capture / g.capture_offered_pct
print(g[["pair", "hour", "capture", "ac1", "t_ac1", "capture_offered_pct",
         "shortfall_x"]].round(3).to_string(index=False))
print(f"\n  median REQUIRED capture : {g.capture.median():.1f}% of the hour's move")
print(f"  median OFFERED capture  : {g.capture_offered_pct.median():.1f}%")
print(f"  median SHORTFALL        : {g.shortfall_x.median():.1f}x")
print(f"  cells where |AC1| clears 2 s.e.: {(g.t_ac1.abs() > 2).sum()} of {len(g)}")

# --- 3. is the softness of the wide hours just bounce? ------------------------
print("\n=== 3. bounce check - does AC1 track the spread? ===")
r_b, p_b = stats.spearmanr(m.half_bp_y, m.ac1)
print(f"  spearman( half-spread , AC1 ) = {r_b:+.3f}  (p={p_b:.4f})")
print("  strongly negative => the wide hours' 'softness' is manufactured by bounce,")
print("  not a real inefficiency, and the disjointness in (1) is even starker.")

wide = m[m.capture > 60]
print(f"\n  wide cells (capture>60%): n={len(wide)}, median AC1={wide.ac1.median():+.3f}, "
      f"median half-spread={wide.half_bp_y.median():.3f}bp")
tight = m[m.capture < 20]
print(f"  tight cells (capture<20%): n={len(tight)}, median AC1={tight.ac1.median():+.3f}, "
      f"median half-spread={tight.half_bp_y.median():.3f}bp")
