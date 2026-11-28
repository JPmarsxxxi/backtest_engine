# === #046 Cell 5 — push the return-attribution weighting: w = uniqueness x |return|^p ===
# Cell 4 diagnosis: the model FOUND the corner (P(long) 0.560 inside vs 0.498 outside, funding_z
# #12 -> #4) but is far too timid about it - the truth inside is 76.1% long. Reason is arithmetic:
# at p=1 the biggest 1% of moves carry only 12.8% of total training weight, so a corner worth ~1%
# of rows still gets ~1/8 of the model's attention.
#
# This is a WEIGHTING problem, not a hand-picking one: no state is named, no threshold is set.
# We only change HOW MUCH a big move counts relative to a small one. AFML 4.6 prescribes weighting
# by "some function of both uniqueness and absolute return" - it does not fix the function.
#
# THE PRE-COMMITTED TEST (written before the run): the failure in Cell 4 was that hit rate did NOT
# rise with confidence (50.41 / 49.84 / 50.10 / 51.16 / 50.00 - flat), which means confidence was
# tracking move SIZE, not direction. So the pass condition is:
#     corr(confidence, correct) > 0  AND hit rate rising monotonically with confidence.
# Net bp alone does NOT count as a pass - Cell 4 already produced +14.62 bp from payoff skew at a
# 50.00% hit rate, and that is not directional skill.
# depth 3 / max_samples 3x held FIXED (Cell 4's winner). 4 fits.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss

tr, va = split == 0, split == 1
res_tr = tr & (lab != 0)
Xtr_b, ytr_b = X.values[res_tr], (lab[res_tr] == 1).astype(int)
Xva_b = X.values[va]
res_va = (lab != 0)[va]
yva_b = (lab[va][res_va] == 1).astype(int)
ll_null_b = log_loss(yva_b, np.full(len(yva_b), yva_b.mean()))
fz, ad = X.funding_z.values, X.adv.values
corner = ((fz < -1.5) & (ad > 1.0))[va]
corner_truth = (lab[va][corner & res_va] == 1).mean()
print("target to beat: model P(long) inside the corner. TRUTH there = {:.4f}. "
      "Cell 4 (p=1) said 0.5603.\n".format(corner_truth))


def econ(side, conf, thr):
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


OUT = []
for p in (1, 2, 3, 4):
    w = uniq[res_tr] * np.abs(fwd[res_tr]) ** p
    w = w / w.mean()
    top1 = np.sort(w)[-int(len(w) * .01):].sum() / w.sum() * 100
    rf = RandomForestClassifier(n_estimators=500, max_depth=3, min_samples_leaf=25,
                                max_features="sqrt", max_samples=min(avgU_b * 3, 0.99),
                                bootstrap=True, random_state=7, n_jobs=-1)
    rf.fit(Xtr_b, ytr_b, sample_weight=w)
    pa = rf.predict_proba(Xva_b)[:, 1]
    side = np.where(pa >= .5, 1, -1)
    conf = np.maximum(pa, 1 - pa)
    auc = roc_auc_score(yva_b, pa[res_va])
    # THE test: does confidence track being RIGHT?
    ok = (np.sign(fwd[va][res_va]) == side[res_va]).astype(float)
    r_cc = np.corrcoef(conf[res_va], ok)[0, 1]
    hits = []
    for thr in (0.50, 0.53, 0.56, 0.60):
        g, nt = econ(side, conf, thr)
        hits.append((thr, len(g), (g > 0).mean() * 100 if len(g) >= 10 else np.nan,
                     nt.mean() if len(g) >= 10 else np.nan))
    mono = all(hits[i][2] <= hits[i + 1][2] for i in range(len(hits) - 1)
               if np.isfinite(hits[i][2]) and np.isfinite(hits[i + 1][2]))
    OUT.append(dict(p=p, top1=top1, auc=auc, r_cc=r_cc, hits=hits, rf=rf, pa=pa,
                    cin=pa[corner].mean(), cout=pa[~corner].mean(), mono=mono))
    print("p={}  top-1% weight share {:>5.1f}%   AUC {:.4f}   corr(conf,correct) {:+.4f}   "
          "P(long) corner {:.4f} / else {:.4f}".format(
              p, top1, auc, r_cc, pa[corner].mean(), pa[~corner].mean()))

print("\n" + "=" * 92)
print("THE PRE-COMMITTED TEST: does hit rate RISE with confidence?")
print("=" * 92)
print("{:>4}{:>22}{:>22}{:>22}{:>22}".format("p", "conf>=.50", "conf>=.53", "conf>=.56", "conf>=.60"))
for o in OUT:
    cells = []
    for thr, n_, h_, nb_ in o["hits"]:
        cells.append("{:>6.2f}% n={:<5}".format(h_, n_) if np.isfinite(h_) else "   -- few --   ")
    print("{:>4}{:>22}{:>22}{:>22}{:>22}".format(o["p"], *cells))
print("\n{:>4}{:>16}{:>14}{:>16}".format("p", "corr(cf,ok)", "monotone?", "verdict"))
for o in OUT:
    ps = (o["r_cc"] > 0) and o["mono"]
    print("{:>4}{:>+16.4f}{:>14}{:>16}".format(
        o["p"], o["r_cc"], "yes" if o["mono"] else "NO", "PASS" if ps else "fail"))

print("\nnet bp per trade (secondary - NOT the pass condition):")
print("{:>4}{:>16}{:>16}{:>16}{:>16}".format("p", "conf>=.50", "conf>=.53", "conf>=.56", "conf>=.60"))
for o in OUT:
    print("{:>4}".format(o["p"]) + "".join(
        "{:>+16.2f}".format(nb) if np.isfinite(nb) else "{:>16}".format("--") for *_, nb in o["hits"]))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
a.plot([o["p"] for o in OUT], [o["cin"] for o in OUT], "o-", color=PAL[0], label="inside corner")
a.plot([o["p"] for o in OUT], [o["cout"] for o in OUT], "o-", color=GRAY, label="everywhere else")
a.axhline(corner_truth, color=PAL[7], ls="--", lw=1.6, label="truth inside ({:.2f})".format(corner_truth))
a.axhline(.5, color="k", lw=.8)
a.set_xlabel("weight exponent p")
a.set_ylabel("mean P(long)")
a.set_title("does conviction climb toward the truth?")
a.legend(fontsize=7)
a = ax[1]
for o, col in zip(OUT, [PAL[0], PAL[1], PAL[3], PAL[5]]):
    a.plot([h[0] for h in o["hits"]], [h[2] for h in o["hits"]], "o-", color=col, label="p={}".format(o["p"]))
a.axhline(50, color=GRAY, ls="--", lw=1.0)
a.set_xlabel("min confidence")
a.set_ylabel("hit rate %")
a.set_title("THE test: must slope UP")
a.legend(fontsize=7)
a = ax[2]
a.bar([o["p"] for o in OUT], [o["r_cc"] for o in OUT], color=[PAL[0] if o["r_cc"] > 0 else PAL[3] for o in OUT])
a.axhline(0, color="k", lw=.8)
a.set_xlabel("weight exponent p")
a.set_ylabel("corr(confidence, correct)")
a.set_title("is confidence about DIRECTION at all?")
cellplot(fig, 5, "weight_push")
