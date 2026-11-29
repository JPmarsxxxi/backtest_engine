# === #046 Cell 8b — did "simpler wins" HOLD on the test set? ===
# NOT a candidate evaluation. Cell 8 was the one-shot: two frozen candidates, both FAILED. The test
# slice is now spent. This cell asks a different question of already-spent data:
#
#   the session's central claim - that model performance falls monotonically as complexity rises -
#   was established ENTIRELY on validation. Does the ordering survive out of sample?
#
# Logged as an ADDITIONAL look at a spent holdout. Every model here was frozen before test (trained
# on train, tuned on val), so each number is legitimately out-of-sample FOR THAT MODEL; what is no
# longer clean is the multiple-comparison count. No decision is taken from this cell.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

tr, va, te = split == 0, split == 1, split == 2
res_tr = tr & (lab != 0)
ytr_b = (lab[res_tr] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()
Xtr_r, Xva_r, Xte_r = X.values[res_tr], X.values[va], X.values[te]
sc = StandardScaler().fit(Xtr_r)
res_te = (lab != 0)[te]
yte_b = (lab[te][res_te] == 1).astype(int)
avgU = float(uniq[res_tr].mean())


def econ(p_te, p_va, thr_q=None):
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
    if len(g) < 3:
        return None
    g, net = np.array(g), np.array(net)
    yrs = (t[te][-1] - t[te][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(23)
    bs = np.array([rng.choice(net, len(net), replace=True).mean() for _ in range(4000)])
    return dict(n=len(g), hit=(g > 0).mean() * 100, net=net.mean(),
                sh=net.mean() / net.std() * np.sqrt(len(net) / yrs), p=(bs > 0).mean())


MODELS = []
lg = LogisticRegression(C=0.3, max_iter=4000).fit(sc.transform(Xtr_r), ytr_b, sample_weight=w)
MODELS.append(("logistic (no tree at all)", 0,
               lg.predict_proba(sc.transform(Xte_r))[:, 1], lg.predict_proba(sc.transform(Xva_r))[:, 1]))
for depth, tag in ((1, "stump forest, depth 1 (tuned winner)"), (3, "forest, depth 3"),
                   (8, "forest, depth 8"), (None, "forest, depth unlimited")):
    rf = RandomForestClassifier(n_estimators=1000, max_depth=depth, max_features=13,
                                min_samples_leaf=5, max_samples=min(avgU * 3, .99),
                                bootstrap=True, random_state=7, n_jobs=-1)
    rf.fit(Xtr_r, ytr_b, sample_weight=w)
    MODELS.append((tag, 99 if depth is None else depth,
                   rf.predict_proba(Xte_r)[:, 1], rf.predict_proba(Xva_r)[:, 1]))

print("=" * 106)
print("DOES 'SIMPLER WINS' HOLD OUT OF SAMPLE?   test = 2024-01-02 .. 2024-07-31")
print("=" * 106)
print("{:<40}{:>10}{:>10}{:>26}{:>20}".format("model", "val AUC", "TEST AUC", "TEST all trades",
                                              "TEST top-decile"))
ROWS = []
for name, d, p_te, p_va in MODELS:
    a_va = roc_auc_score((lab[va][(lab != 0)[va]] == 1).astype(int), p_va[(lab != 0)[va]])
    a_te = roc_auc_score(yte_b, p_te[res_te])
    e_all, e_top = econ(p_te, p_va), econ(p_te, p_va, .90)
    fa = "n={:<4} {:+.2f}bp".format(e_all["n"], e_all["net"]) if e_all else "--"
    ft = "n={:<4} {:+.2f}bp".format(e_top["n"], e_top["net"]) if e_top else "--"
    ROWS.append(dict(name=name, d=d, a_va=a_va, a_te=a_te,
                     net_all=e_all["net"] if e_all else np.nan,
                     net_top=e_top["net"] if e_top else np.nan,
                     hit_all=e_all["hit"] if e_all else np.nan,
                     p_all=e_all["p"] if e_all else np.nan))
    print("{:<40}{:>10.4f}{:>10.4f}{:>26}{:>20}".format(name, a_va, a_te, fa, ft))

R = pd.DataFrame(ROWS)
rho_va = R.a_va.corr(R.d, method="spearman")
rho_te = R.a_te.corr(R.d, method="spearman")
print("\nSpearman corr(complexity, AUC):   validation {:+.2f}   TEST {:+.2f}".format(rho_va, rho_te))
print("   negative = simpler is better. The claim HOLDS out of sample if the test value is also negative.")
print("\nbest TEST AUC: {} ({:.4f})     best TEST net: {} ({:+.2f} bp)".format(
    R.loc[R.a_te.idxmax(), "name"], R.a_te.max(),
    R.loc[R.net_all.idxmax(), "name"], R.net_all.max()))
print("\nreminder - Cell 8's pre-registered one-shot: A logistic top-decile FAILED (-2.44, P 0.408),")
print("B #045 rule FAILED (+11.86, P 0.662). Nothing here changes that; both were the frozen candidates.")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
a = ax[0]
a.plot(R.d, R.a_va, "o-", color=GRAY, label="validation")
a.plot(R.d, R.a_te, "o-", color=PAL[0], lw=2, label="TEST")
a.axhline(.5, color="k", ls="--", lw=1.2, label="coin flip")
a.set_xticks(R.d)
a.set_xticklabels(["linear", "d1", "d3", "d8", "unlim"], fontsize=8)
a.set_xlabel("model complexity")
a.set_ylabel("AUC")
a.set_title("does the complexity ordering survive?")
a.legend(fontsize=7)
a = ax[1]
a.bar(np.arange(len(R)) - .2, R.net_all, .4, color=PAL[0], label="all trades")
a.bar(np.arange(len(R)) + .2, R.net_top, .4, color=PAL[3], label="top decile")
a.axhline(0, color="k", lw=1.0)
a.set_xticks(np.arange(len(R)))
a.set_xticklabels(["linear", "d1", "d3", "d8", "unlim"], fontsize=8)
a.set_ylabel("net bp / trade on TEST")
a.set_title("economics on test")
a.legend(fontsize=7)
cellplot(fig, 10, "complexity_on_test")
