# === #046 Cell 7 — the BOTTOM of the ladder, like-for-like, plus the rule itself as a benchmark ===
# The search says complexity hurts monotonically and depth=1 wins. A depth-1 stump splits on ONE
# feature at ONE threshold, so a stump forest has NO interactions - only additive effects. That is
# precisely the regime where a linear model should compete, and we never tested one on THIS task:
# Cell 2's logistic ran on the old 3-class label, before we dropped "flat" and changed the weights.
#
# Five models, identical rows / splits / weights / cost accounting:
#   1. logistic regression, all 19 features            (linear, additive, no interactions)
#   2. logistic regression, funding_z ALONE            (one feature, linear)
#   3. a single decision stump, all 19 features        (one feature, one threshold, no averaging)
#   4. the tuned 1000-stump forest                     (Cell 6b winner)
#   5. #045's HAND-WRITTEN RULE                        (funding_z < -1.5 AND adv > 1.0) - the thing
#      the whole arc is trying to beat, scored here on the same val set and the same tolls for the
#      first time. Every previous comparison used its own window and accounting.
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

tr, va = split == 0, split == 1
res_tr = tr & (lab != 0)
res_va = (lab != 0)[va]
ytr_b = (lab[res_tr] == 1).astype(int)
yva_b = (lab[va][res_va] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()                  # w_p=0: the search says no |return| weighting
sc = StandardScaler().fit(X.values[res_tr])
Xtr_s, Xva_s = sc.transform(X.values[res_tr]), sc.transform(X.values[va])
Xtr_r, Xva_r = X.values[res_tr], X.values[va]
fi = list(X.columns).index("funding_z")


def readout(name, side, conf, thr_q=None):
    """identical accounting to every other cell: non-overlapping trades, FTMO tolls."""
    thr = -np.inf if thr_q is None else np.quantile(conf[np.isfinite(conf)], thr_q)
    vidx = np.where(va)[0]
    busy, g, net = -1, [], []
    for i, gi in enumerate(vidx):
        if side[i] == 0 or conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        g.append(gr)
        net.append(gr - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    if len(g) < 5:
        return None
    g, net = np.array(g), np.array(net)
    yrs = (t[va][-1] - t[va][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(5)
    bs = np.array([rng.choice(net, len(net), replace=True).mean() for _ in range(2000)])
    return dict(name=name, n=len(g), hit=(g > 0).mean() * 100, gross=g.mean(), net=net.mean(),
                sh=net.mean() / net.std() * np.sqrt(len(net) / yrs),
                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), pgt=(bs > 0).mean())


ROWS, AUCS = [], {}

# 1. logistic, all features
best_lg = None
for C in (0.0003, 0.003, 0.03, 0.3):
    m = LogisticRegression(C=C, max_iter=4000).fit(Xtr_s, ytr_b, sample_weight=w)
    p = m.predict_proba(Xva_s)[:, 1]
    a_ = roc_auc_score(yva_b, p[res_va])
    if best_lg is None or a_ > best_lg[0]:
        best_lg = (a_, p, C)
AUCS["logistic (19 feats)"] = best_lg[0]
p = best_lg[1]
ROWS.append(readout("logistic (19 feats)", np.where(p >= .5, 1, -1), np.maximum(p, 1 - p)))
ROWS.append(readout("logistic (19) top-decile", np.where(p >= .5, 1, -1), np.maximum(p, 1 - p), .90))

# 2. logistic on funding_z alone
m = LogisticRegression(C=1.0, max_iter=4000).fit(Xtr_s[:, [fi]], ytr_b, sample_weight=w)
p1 = m.predict_proba(Xva_s[:, [fi]])[:, 1]
AUCS["logistic (funding_z only)"] = roc_auc_score(yva_b, p1[res_va])
ROWS.append(readout("logistic (funding_z only)", np.where(p1 >= .5, 1, -1), np.maximum(p1, 1 - p1)))

# 3. a single stump
st = DecisionTreeClassifier(max_depth=1, random_state=7).fit(Xtr_r, ytr_b, sample_weight=w)
ps = st.predict_proba(Xva_r)[:, 1]
AUCS["single stump"] = roc_auc_score(yva_b, ps[res_va])
ROWS.append(readout("single stump", np.where(ps >= .5, 1, -1), np.maximum(ps, 1 - ps)))
sf = list(X.columns)[int(st.tree_.feature[0])]
print("the single stump splits on: {} <= {:.4f}\n".format(sf, st.tree_.threshold[0]))

# 4. tuned stump forest (Cell 6b winner)
rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                            max_samples=min(float(uniq[res_tr].mean()) * 3, .99),
                            bootstrap=True, random_state=7, n_jobs=-1).fit(Xtr_r, ytr_b, sample_weight=w)
pf = rf.predict_proba(Xva_r)[:, 1]
AUCS["stump forest (tuned)"] = roc_auc_score(yva_b, pf[res_va])
ROWS.append(readout("stump forest (tuned)", np.where(pf >= .5, 1, -1), np.maximum(pf, 1 - pf)))
ROWS.append(readout("stump forest top-decile", np.where(pf >= .5, 1, -1), np.maximum(pf, 1 - pf), .90))

# 5. #045's hand-written rule, same val set, same tolls
fz, ad = X.funding_z.values, X.adv.values
rule = ((fz < -1.5) & (ad > 1.0))[va]
ROWS.append(readout("#045 RULE (hand-written)", np.where(rule, 1, 0).astype(int),
                    np.where(rule, 1.0, -np.inf)))
AUCS["#045 rule (as a score)"] = roc_auc_score(yva_b, rule[res_va].astype(float))

print("=" * 108)
print("AUC on validation (resolved rows) - the whole ladder, bottom to top")
print("=" * 108)
for k, v in sorted(AUCS.items(), key=lambda kv: -kv[1]):
    print("   {:<30}{:.4f}".format(k, v))
print("   (#045's rule scores near 0.50 as a RANKER by construction - it is a yes/no trigger that")
print("    says nothing about the 99% of bars it does not fire on. Judge it on the table below.)")

print("\n" + "=" * 108)
print("ECONOMICS - identical non-overlapping accounting, FTMO tolls, validation window")
print("=" * 108)
print("{:<28}{:>8}{:>9}{:>11}{:>11}{:>9}{:>22}{:>9}".format(
    "model", "trades", "hit %", "gross bp", "net bp", "Sharpe", "95% CI on net", "P(>0)"))
for r in ROWS:
    if r is None:
        continue
    print("{:<28}{:>8}{:>8.2f}%{:>11.2f}{:>+11.2f}{:>9.2f}{:>22}{:>9.3f}".format(
        r["name"], r["n"], r["hit"], r["gross"], r["net"], r["sh"],
        "[{:+.1f}, {:+.1f}]".format(r["lo"], r["hi"]), r["pgt"]))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
a = ax[0]
nm = [r["name"] for r in ROWS if r]
nv = [r["net"] for r in ROWS if r]
cc = [PAL[7] if "RULE" in n else (PAL[0] if v > 0 else PAL[3]) for n, v in zip(nm, nv)]
a.barh(np.arange(len(nm)), nv, color=cc)
for i, r in enumerate([r for r in ROWS if r]):
    a.plot([r["lo"], r["hi"]], [i, i], color="k", lw=1.2)
a.axvline(0, color="k", lw=1.0)
a.set_yticks(np.arange(len(nm)))
a.set_yticklabels(nm, fontsize=7)
a.set_xlabel("net bp per trade (bars = mean, line = 95% CI)")
a.set_title("the whole ladder, same accounting")
a = ax[1]
ks = sorted(AUCS, key=lambda k: AUCS[k])
a.barh(np.arange(len(ks)), [AUCS[k] for k in ks], color=PAL[0])
a.axvline(.5, color="k", ls="--", lw=1.2)
a.set_xlim(.48, .60)
a.set_yticks(np.arange(len(ks)))
a.set_yticklabels(ks, fontsize=7)
a.set_xlabel("validation AUC")
a.set_title("ranking skill")
cellplot(fig, 8, "full_ladder")
