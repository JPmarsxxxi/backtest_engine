# User's critique: the label was "which barrier was touched first", NOT "would this trade have made
# money after costs". Those are different populations. The binary model TRAINED only on bars where a
# barrier was touched (resolved), but at trade time it takes a position on EVERY bar - including the
# ~46% that never touch a barrier and exit at the 12h time limit for a small move minus a full toll.
# Quantify the gap.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

tr, va, te = split == 0, split == 1, split == 2
res_tr = tr & (lab != 0)
ytr = (lab[res_tr] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()
rf8 = RandomForestClassifier(n_estimators=1000, max_depth=8, max_features=13, min_samples_leaf=5,
                             max_samples=min(float(uniq[res_tr].mean()) * 3, .99),
                             bootstrap=True, random_state=7, n_jobs=-1).fit(X.values[res_tr], ytr, sample_weight=w)

for nm, msk in (("VALIDATION", va), ("TEST", te)):
    p = rf8.predict_proba(X.values[msk])[:, 1]
    side = np.where(p >= .5, 1, -1)
    idx = np.where(msk)[0]
    busy, rows = -1, []
    for i, gi in enumerate(idx):
        if gi <= busy:
            continue
        e = tend[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        cost = COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])
        rows.append((lab[gi] != 0, gr, gr - cost, cost))
        busy = e
    d = pd.DataFrame(rows, columns=["resolved", "gross", "net", "cost"])
    print("=" * 88)
    print("{}  - the trades the model actually takes, split by whether a barrier was touched".format(nm))
    print("=" * 88)
    print("{:<26}{:>8}{:>9}{:>12}{:>12}{:>12}".format("population", "n", "share", "gross bp", "cost bp", "net bp"))
    for lbl, sub in (("barrier touched (TRAINED on)", d[d.resolved]),
                     ("timed out (NEVER trained on)", d[~d.resolved]),
                     ("ALL trades taken", d)):
        print("{:<26}{:>8}{:>8.0f}%{:>12.2f}{:>12.2f}{:>+12.2f}".format(
            lbl, len(sub), len(sub) / len(d) * 100, sub.gross.mean(), sub.cost.mean(), sub.net.mean()))
    tw = d[~d.resolved]
    print("\n  the timed-out trades: {:.0f}% of what it trades, mean gross {:+.2f} bp against a "
          "{:.2f} bp toll".format(len(tw) / len(d) * 100, tw.gross.mean(), tw.cost.mean()))
    print("  they contribute {:+.2f} bp/trade to the blended result; the barrier trades contribute "
          "{:+.2f}".format(tw.net.mean() * len(tw) / len(d), d[d.resolved].net.mean() * len(d[d.resolved]) / len(d)))
    print("  -> if the model could simply SKIP the timed-out ones, net/trade would be "
          "{:+.2f} bp instead of {:+.2f}\n".format(d[d.resolved].net.mean(), d.net.mean()))

# how far apart are the two candidate labels?
print("=" * 88)
print("HOW DIFFERENT ARE THE TWO LABELS?  (whole sample, long side)")
print("=" * 88)
ok = np.isfinite(fwd) & (np.arange(len(lab)) + 144 < len(lab)) & (split >= 0)
cost_all = COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[np.minimum(tend, len(cum_r) - 1)] - cum_r)
net_long = fwd * 1e4 - cost_all
lab_dir = (lab == 1).astype(int)                      # what we USED
lab_prof = (net_long > 0).astype(int)                 # what the user proposes
a = lab_dir[ok]
b = lab_prof[ok]
print("  label 'upper barrier first'      : {:.1f}% positive".format(a.mean() * 100))
print("  label 'long is profitable net'   : {:.1f}% positive".format(b.mean() * 100))
print("  they AGREE on {:.1f}% of bars; disagree on {:.1f}%".format((a == b).mean() * 100, (a != b).mean() * 100))
dis = ok & (lab_dir != lab_prof)
print("  of the disagreements, {:.1f}% are bars the OLD label called flat/short but that were "
      "actually profitable long".format((lab_prof[dis] == 1).mean() * 100))
print("\n  mean cost charged per bar {:.2f} bp vs mean |12h move| {:.1f} bp  -> cost is {:.1f}% of a typical move"
      .format(cost_all[ok].mean(), np.abs(fwd[ok]).mean() * 1e4,
              cost_all[ok].mean() / (np.abs(fwd[ok]).mean() * 1e4) * 100))
