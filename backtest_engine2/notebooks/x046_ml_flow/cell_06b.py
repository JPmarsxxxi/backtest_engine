# === #046 Cell 6b — the tuned winner: does it make money, and does confidence track direction? ===
# Search winner: max_depth=1 (a DECISION STUMP - one question), max_features=13, leaf=5,
# max_samples=3x, w_p=0 (uniqueness only, NO move-size weighting).
# Same pre-committed test as Cell 5: hit rate must RISE with confidence. Net bp alone is not a pass.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

R = pd.read_parquet("hpsearch.parquet")
b = R.iloc[0]
md = None if pd.isna(b.max_depth) else int(b.max_depth)
print("winner: depth={}  max_features={}  leaf={}  max_samples={}x  w_p={}  (val AUC {:.4f})\n".format(
    md, int(b.max_features), int(b.min_samples_leaf), int(b.ms_mult), int(b.w_p), b.auc))

tr, va = split == 0, split == 1
res_tr = tr & (lab != 0)
Xtr_b, ytr_b = X.values[res_tr], (lab[res_tr] == 1).astype(int)
u_tr, f_tr = uniq[res_tr], np.abs(fwd[res_tr])
w = (u_tr * f_tr ** int(b.w_p)) / (u_tr * f_tr ** int(b.w_p)).mean()
rf = RandomForestClassifier(n_estimators=1000, max_depth=md, max_features=int(b.max_features),
                            min_samples_leaf=int(b.min_samples_leaf),
                            max_samples=min(float(u_tr.mean()) * int(b.ms_mult), .99),
                            bootstrap=True, random_state=7, n_jobs=-1)
rf.fit(Xtr_b, ytr_b, sample_weight=w)
Xva_b = X.values[va]
res_va = (lab != 0)[va]
pa = rf.predict_proba(Xva_b)[:, 1]
side = np.where(pa >= .5, 1, -1)
conf = np.maximum(pa, 1 - pa)
yva_b = (lab[va][res_va] == 1).astype(int)
ok = (np.sign(fwd[va][res_va]) == side[res_va]).astype(float)
print("refit with 1000 trees: AUC {:.4f}   corr(conf,correct) {:+.4f}".format(
    roc_auc_score(yva_b, pa[res_va]), np.corrcoef(conf[res_va], ok)[0, 1]))


def econ(thr):
    vidx = np.where(va)[0]
    busy, g, net = -1, [], []
    for i, gi in enumerate(vidx):
        if conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        g.append(gr)
        net.append(gr - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    return np.array(g), np.array(net)


qs = np.quantile(conf, [0, .5, .75, .9, .95])
print("\nTHE PRE-COMMITTED TEST - hit rate must RISE with confidence")
print("{:>10}{:>9}{:>10}{:>11}{:>11}{:>11}{:>12}{:>9}".format(
    "min conf", "trades", "hit %", "avg WIN", "avg LOSS", "net bp", "break-even", "Sharpe"))
hs = []
for thr in qs:
    g, nt = econ(thr)
    if len(g) < 10:
        print("{:>10.4f}{:>9}   -- too few --".format(thr, len(g)))
        continue
    w_, l_ = g[g > 0], g[g <= 0]
    be = (abs(l_.mean()) + COMM_RT + SPREAD_RT) / (w_.mean() + abs(l_.mean()))
    yrs = (t[va][-1] - t[va][0]) / np.timedelta64(365, "D")
    hs.append((g > 0).mean() * 100)
    print("{:>10.4f}{:>9}{:>9.2f}%{:>+11.1f}{:>+11.1f}{:>+11.2f}{:>11.2f}%{:>9.2f}".format(
        thr, len(g), (g > 0).mean() * 100, w_.mean(), l_.mean(), nt.mean(), be * 100,
        nt.mean() / nt.std() * np.sqrt(len(nt) / yrs)))
mono = all(hs[i] <= hs[i + 1] for i in range(len(hs) - 1))
print("\n  hit rate monotonically rising?  {}   ->  {}".format(
    "YES" if mono else "NO", "PASS" if mono else "FAIL"))

# bootstrap the top-decile bucket
g, nt = econ(qs[3])
rng = np.random.default_rng(3)
bs = np.array([rng.choice(nt, len(nt), replace=True).mean() for _ in range(4000)])
print("  top-decile-confidence trades: n={:,}  net {:+.2f} bp  95% CI [{:+.2f}, {:+.2f}]  "
      "P(net>0)={:.3f}".format(len(nt), nt.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
                               (bs > 0).mean()))

fz, ad = X.funding_z.values, X.adv.values
corner = ((fz < -1.5) & (ad > 1.0))[va]
print("\ncorner: model P(long) {:.4f} inside vs {:.4f} outside   (truth inside 0.7610; "
      "Cell 4 model said 0.5603)".format(pa[corner].mean(), pa[~corner].mean()))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
a = ax[0]
qq = np.quantile(conf[res_va], np.linspace(0, 1, 11))
mids, hits = [], []
for i in range(10):
    m = (conf[res_va] >= qq[i]) & (conf[res_va] <= qq[i + 1])
    if m.sum() > 50:
        mids.append((qq[i] + qq[i + 1]) / 2)
        hits.append(ok[m].mean() * 100)
a.plot(mids, hits, "o-", color=PAL[0])
a.axhline(50, color="k", ls="--", lw=1.2, label="coin flip")
a.set_xlabel("confidence decile (midpoint)")
a.set_ylabel("directional hit rate %")
a.set_title("does confidence track being RIGHT?")
a.legend(fontsize=8)
a = ax[1]
imp = pd.Series(rf.feature_importances_, index=list(X.columns)).sort_values().tail(12)
a.barh(np.arange(len(imp)), imp.values,
       color=[PAL[7] if k in ("funding_z", "adv") else PAL[0] for k in imp.index])
a.set_yticks(np.arange(len(imp)))
a.set_yticklabels(imp.index, fontsize=7)
a.set_title("stump-forest split frequency\nhighlighted = #045 rule inputs", fontsize=9)
cellplot(fig, 7, "tuned_winner")
