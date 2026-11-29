# === #046 Cell 5b — why did pushing the weighting make it WORSE? ===
# My premise in proposing it: "the squeeze corner is where the big moves are, so weighting by move
# size makes those bars dominate automatically." Pushing p made corner conviction fall 0.560 -> 0.521
# and AUC fall 0.574 -> 0.567. Test the premise directly: of the biggest moves, how many ARE the corner?
import numpy as np, pandas as pd

tr = split == 0
res_tr = tr & (lab != 0)
fz, ad = X.funding_z.values, X.adv.values
corner_all = (fz < -1.5) & (ad > 1.0)
a = np.abs(fwd)

print("PREMISE: 'the corner is where the big moves are'.  Testing both directions.\n")
print("direction 1 - are CORNER bars big movers?   (this is the part I got right)")
c_tr = corner_all & res_tr
o_tr = (~corner_all) & res_tr
print("   mean |return| in corner {:>7.1f} bp   vs elsewhere {:>7.1f} bp   ratio {:.2f}x".format(
    a[c_tr].mean() * 1e4, a[o_tr].mean() * 1e4, a[c_tr].mean() / a[o_tr].mean()))

print("\ndirection 2 - are BIG MOVERS the corner?   (this is the part that decides the weighting)")
print("   {:<26}{:>14}{:>16}{:>16}".format("top X% by |return|", "rows", "of which corner", "corner share"))
idx = np.where(res_tr)[0]
order = idx[np.argsort(-a[idx])]
for pct in (0.1, 0.5, 1.0, 5.0, 100.0):
    k = max(1, int(len(order) * pct / 100))
    sel = order[:k]
    nc = int(corner_all[sel].sum())
    print("   {:<26}{:>14,}{:>16,}{:>15.2f}%".format(
        "top {}%".format(pct) if pct < 100 else "all resolved", k, nc, nc / k * 100))

print("\n   -> if the corner share of the biggest movers is LOW, then weighting by |return| aims the")
print("      model at big moves in GENERAL, most of which are not squeezes. That dilutes rather")
print("      than concentrates, and it gets worse as p rises.")

print("\nwhat ARE the biggest movers?  (top 0.5% by |return|, resolved train rows)")
k = max(1, int(len(order) * 0.005))
sel = order[:k]
print("   long-label {:.1f}%   short-label {:.1f}%   -> {}".format(
    (lab[sel] == 1).mean() * 100, (lab[sel] == -1).mean() * 100,
    "DIRECTIONLESS - both tails equally" if abs((lab[sel] == 1).mean() - (lab[sel] == -1).mean()) < .1
    else "directional"))
print("   mean funding_z {:+.3f} (all-sample mean {:+.3f})   mean adv {:+.3f}".format(
    np.nanmean(fz[sel]), np.nanmean(fz[res_tr]), np.nanmean(ad[sel])))
print("   date spread: {} distinct months".format(len(set(pd.DatetimeIndex(t[sel]).to_period("M")))))
top_m = pd.Series(pd.DatetimeIndex(t[sel]).to_period("M")).value_counts().head(5)
print("   most concentrated months: {}".format(", ".join(
    "{} ({:,})".format(m, c) for m, c in top_m.items())))
