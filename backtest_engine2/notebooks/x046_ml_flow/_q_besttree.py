# full stats for the best tree model on test - numbers already computed in Cell 8b, just not printed.
# No new model, no new fit. Post-hoc: this was NOT a pre-registered candidate.
import numpy as np
from sklearn.ensemble import RandomForestClassifier

tr, va, te = split == 0, split == 1, split == 2
res_tr = tr & (lab != 0)
ytr_b = (lab[res_tr] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()
rf8 = RandomForestClassifier(n_estimators=1000, max_depth=8, max_features=13, min_samples_leaf=5,
                             max_samples=min(float(uniq[res_tr].mean()) * 3, .99),
                             bootstrap=True, random_state=7, n_jobs=-1)
rf8.fit(X.values[res_tr], ytr_b, sample_weight=w)
p_te, p_va = rf8.predict_proba(X.values[te])[:, 1], rf8.predict_proba(X.values[va])[:, 1]


def full(p_te, p_va, thr_q, tag):
    side = np.where(p_te >= .5, 1, -1)
    conf = np.maximum(p_te, 1 - p_te)
    thr = -np.inf if thr_q is None else float(np.quantile(np.maximum(p_va, 1 - p_va), thr_q))
    tidx = np.where(te)[0]
    busy, g, net = -1, [], []
    for i, gi in enumerate(tidx):
        if conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        g.append(gr)
        net.append(gr - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    g, net = np.array(g), np.array(net)
    yrs = (t[te][-1] - t[te][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(31)
    bs = np.array([rng.choice(net, len(net), replace=True).mean() for _ in range(10000)])
    wn, ls = g[g > 0], g[g <= 0]
    be = (abs(ls.mean()) + COMM_RT + SPREAD_RT) / (wn.mean() + abs(ls.mean()))
    print("{:<26}n={:<5} hit {:.2f}%  gross {:+.2f}  net {:+.2f} bp  Sharpe {:+.2f}  "
          "95% CI [{:+.1f}, {:+.1f}]  P(>0) {:.3f}".format(
              tag, len(g), (g > 0).mean() * 100, g.mean(), net.mean(),
              net.mean() / net.std() * np.sqrt(len(net) / yrs),
              np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs > 0).mean()))
    print("{:<26}avg win {:+.1f}  avg loss {:+.1f}  break-even hit {:.2f}%  "
          "-> margin {:+.2f}pp\n".format("", wn.mean(), ls.mean(), be * 100,
                                         ((g > 0).mean() - be) * 100))


print("BEST TREE MODEL ON TEST = random forest, depth 8 (post-hoc; NOT pre-registered)\n")
full(p_te, p_va, None, "all trades")
full(p_te, p_va, .90, "top-decile confidence")
print("for comparison, the two PRE-REGISTERED candidates from Cell 8:")
print("   A logistic top-decile   n=234  hit 51.71%  net  -2.44 bp  P(>0) 0.408   FAIL")
print("   B #045 hand-written     n=30   hit 56.67%  net +11.86 bp  P(>0) 0.662   FAIL")
