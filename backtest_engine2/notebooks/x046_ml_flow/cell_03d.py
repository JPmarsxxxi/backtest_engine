# === #046 Cell 3d — two questions the user asked, answered on the data ===
# (A) PAYOFF ASYMMETRY. Hit rate alone does not decide profitability. What are the wins vs losses,
#     and what hit rate would we actually need at this payoff and this cost?
# (B) DID THE MODEL EVER LOOK AT THE MECHANISM? The squeeze state is a tiny corner of the sample.
#     A model scored on AVERAGE loss over 253k rows has almost no incentive to fit a 1% corner.
import numpy as np, pandas as pd

cls = list(best["rf"].classes_)
pp, side, conf = best["pp"], np.array(cls)[best["pp"].argmax(1)], best["pp"].max(1)
vidx = np.where(va)[0]

print("=" * 92)
print("(A) PAYOFF ASYMMETRY - are the wins bigger than the losses?")
print("=" * 92)
for thr in (0.0, 0.40):
    busy, g, net = -1, [], []
    for i, gi in enumerate(vidx):
        if side[i] == 0 or conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        gross = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        g.append(gross)
        net.append(gross - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    g, net = np.array(g), np.array(net)
    w, l = g[g > 0], g[g <= 0]
    hit = (g > 0).mean()
    be = (abs(l.mean()) + COMM_RT + SPREAD_RT) / (w.mean() + abs(l.mean()))
    print("conf>={:.2f}  n={:,}   hit {:.2%}   avg WIN {:+.1f} bp   avg LOSS {:+.1f} bp   "
          "win/loss {:.2f}".format(thr, len(g), hit, w.mean(), l.mean(), w.mean() / abs(l.mean())))
    print("            expectancy {:+.2f} bp/trade   BREAK-EVEN hit rate at this payoff = {:.2%}"
          "   -> margin {:+.2f}pp".format(net.mean(), be, (hit - be) * 100))

print("\n" + "=" * 92)
print("(B) HOW BIG IS THE MECHANISM'S CORNER, AND DID THE MODEL GO THERE?")
print("=" * 92)
fz, ad = X.funding_z.values, X.adv.values
tr_m, va_m = split == 0, split == 1
print("{:<34}{:>12}{:>10}{:>12}{:>12}{:>12}".format(
    "state", "train rows", "% of tr", "train N_eff", "val rows", "val long%"))
STATES = [("ALL BARS", np.ones(len(fz), bool)),
          ("funding_z < 0 (any crowding)", fz < 0),
          ("funding_z < -1.0", fz < -1.0),
          ("funding_z < -1.5 (the rule)", fz < -1.5),
          ("funding_z < -1.5 AND adv > 1.0", (fz < -1.5) & (ad > 1.0))]
for nm, st in STATES:
    a_, b_ = st & tr_m, st & va_m
    lv = lab[b_]
    print("{:<34}{:>12,}{:>9.2f}%{:>12,.0f}{:>12,}{:>11.1f}%".format(
        nm, int(a_.sum()), a_.sum() / tr_m.sum() * 100, a_.sum() * uniq[a_].mean() if a_.sum() else 0,
        int(b_.sum()), (lv == 1).mean() * 100 if b_.sum() else np.nan))

print("\nwhat the TRUTH says inside the mechanism's corner (validation):")
print("{:<34}{:>10}{:>10}{:>10}{:>14}".format("state", "long%", "short%", "flat%", "long-short"))
for nm, st in STATES:
    b_ = st & va_m
    if b_.sum() < 30:
        print("{:<34}{:>10}   -- too few --".format(nm, int(b_.sum())))
        continue
    lv = lab[b_]
    L, S = (lv == 1).mean() * 100, (lv == -1).mean() * 100
    print("{:<34}{:>9.1f}%{:>9.1f}%{:>9.1f}%{:>+13.1f}pp".format(nm, L, S, (lv == 0).mean() * 100, L - S))

print("\nwhat the MODEL says inside the same corner (validation):")
print("{:<34}{:>12}{:>12}{:>12}".format("state", "pred long%", "pred short%", "pred flat%"))
for nm, st in STATES:
    b_ = st[va]
    if b_.sum() < 30:
        continue
    sd = side[b_]
    print("{:<34}{:>11.1f}%{:>11.1f}%{:>11.1f}%".format(
        nm, (sd == 1).mean() * 100, (sd == -1).mean() * 100, (sd == 0).mean() * 100))
