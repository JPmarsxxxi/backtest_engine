# === #046 Cell 4 — RUNG 2b: BINARY long/short, return-attribution weights, NO hand-picked states ===
# The Cell-3 forest scored well on the wrong half: AUC 0.677 for "will a barrier be touched" but only
# 0.559 for "which one". The mechanism it was supposed to find lives in 1% of bars (funding_z < -1.5
# AND adv > 1.0), where the truth is long 54.7% vs short 17.2% (+37.5pp) against +0.5pp everywhere
# else. A model graded on its AVERAGE over 253k rows can ignore a 1% corner almost for free.
#
# The fix is NOT to hand it the corner (that installs the answer). It is to stop scoring a 5bp bar
# and a 300bp bar as equally important. AFML 4.6:
#   "labels associated with large absolute returns should be given more importance than labels with
#    negligible absolute returns. In short, we need to weight observations by some function of both
#    uniqueness and absolute return."
#   "The 'neutral' case is unnecessary, as it can be implied by a '-1' or '1' prediction with low
#    confidence. This is one of several reasons I would generally advise you to drop 'neutral' cases."
#
# So: ALL bars kept, NO state restriction, NO threshold. Two changes only -
#   (1) binary long/short, flat implied by low confidence
#   (2) sample weight = uniqueness x |attributed return|
# Identical depth grid to Cell 3 so the comparison is like-for-like. 6 fits, pre-registered.
import numpy as np, pandas as pd, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss

tr, va = split == 0, split == 1
res_tr = tr & (lab != 0)                      # AFML: train on resolved only; flat is a low-conf call
Xtr_b, ytr_b = X.values[res_tr], (lab[res_tr] == 1).astype(int)
w_b = uniq[res_tr] * np.abs(fwd[res_tr])
w_b = w_b / w_b.mean()                        # AFML: scale so the mean weight is 1
avgU_b = float(uniq[res_tr].mean())
Xva_b = X.values[va]
res_va = (lab != 0)[va]
yva_b = (lab[va][res_va] == 1).astype(int)
base_long = yva_b.mean()
ll_null_b = log_loss(yva_b, np.full(len(yva_b), base_long))

print("train on RESOLVED bars only: {:,} rows (of {:,})   avgU {:.5f}".format(
    int(res_tr.sum()), int(tr.sum()), avgU_b))
print("weights = uniqueness x |return|:  min {:.4f}  median {:.4f}  max {:.2f}  "
      "(top 1% carry {:.1f}% of total weight)".format(
          w_b.min(), np.median(w_b), w_b.max(),
          np.sort(w_b)[-int(len(w_b) * .01):].sum() / w_b.sum() * 100))
print("val: {:,} resolved rows, base rate long {:.4f}\n".format(len(yva_b), base_long))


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


print("{:>7}{:>9}{:>10}{:>13}{:>10}{:>10}{:>10}".format(
    "depth", "max_smp", "AUC", "McFadden R2", "trades", "gross bp", "net bp"))
RES2, best2 = [], None
for depth in (3, 5, 8):
    for mult in (1, 3):
        rf = RandomForestClassifier(n_estimators=500, max_depth=depth, min_samples_leaf=25,
                                    max_features="sqrt", max_samples=min(avgU_b * mult, 0.99),
                                    bootstrap=True, random_state=7, n_jobs=-1)
        rf.fit(Xtr_b, ytr_b, sample_weight=w_b)
        p_all = rf.predict_proba(Xva_b)[:, 1]
        auc = roc_auc_score(yva_b, p_all[res_va])
        mcf = 1 - log_loss(yva_b, np.clip(p_all[res_va], 1e-9, 1 - 1e-9)) / ll_null_b
        side = np.where(p_all >= .5, 1, -1)
        conf = np.maximum(p_all, 1 - p_all)
        g, nt = econ(side, conf, 0.0)
        RES2.append(dict(depth=depth, mult=mult, auc=auc, mcf=mcf, rf=rf, p=p_all,
                         side=side, conf=conf, n=len(g), gross=g.mean(), net=nt.mean()))
        print("{:>7}{:>9}{:>10.4f}{:>13.4f}{:>10}{:>10.2f}{:>+10.2f}".format(
            depth, "{}x".format(mult), auc, mcf, len(g), g.mean(), nt.mean()))
        if best2 is None or auc > best2["auc"]:
            best2 = RES2[-1]

print("\nbest by validation AUC: depth {} / max_samples {}x  ->  AUC {:.4f}".format(
    best2["depth"], best2["mult"], best2["auc"]))
print("  rung 2 (3-class) direction AUC was 0.5588 - like-for-like comparison\n")

print("{:>10}{:>9}{:>10}{:>11}{:>11}{:>11}{:>12}{:>10}".format(
    "min conf", "trades", "hit %", "avg WIN", "avg LOSS", "net bp", "break-even", "Sharpe"))
for thr in (0.50, 0.52, 0.55, 0.58, 0.60):
    g, nt = econ(best2["side"], best2["conf"], thr)
    if len(g) < 10:
        print("{:>10.2f}{:>9}   -- too few trades --".format(thr, len(g)))
        continue
    w_, l_ = g[g > 0], g[g <= 0]
    be = (abs(l_.mean()) + COMM_RT + SPREAD_RT) / (w_.mean() + abs(l_.mean()))
    yrs = (t[va][-1] - t[va][0]) / np.timedelta64(365, "D")
    print("{:>10.2f}{:>9}{:>9.2f}%{:>+11.1f}{:>+11.1f}{:>+11.2f}{:>11.2f}%{:>10.2f}".format(
        thr, len(g), (g > 0).mean() * 100, w_.mean(), l_.mean(), nt.mean(), be * 100,
        nt.mean() / nt.std() * np.sqrt(len(nt) / yrs)))

# ---- did move-size weighting move #045's inputs up the ranking, without being told to? ---------
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(0)
ridx = np.where(res_va)[0]
sub = rng.choice(ridx, size=min(20000, len(ridx)), replace=False)
pi = permutation_importance(best2["rf"], Xva_b[sub], (lab[va][sub] == 1).astype(int),
                            n_repeats=5, scoring="neg_log_loss", random_state=0, n_jobs=-1)
imp2 = pd.Series(pi.importances_mean, index=list(X.columns)).sort_values(ascending=False)
print("\nPERMUTATION IMPORTANCE (binary, move-size weighted):")
for k, v in imp2.head(8).items():
    print("   {:<16}{:+.6f}{}".format(k, v, "   <- #045 rule input" if k in ("funding_z", "adv") else ""))
print("   #045 inputs now rank: funding_z #{}, adv #{} of {}   (rung 2 was #12 and #10)".format(
    list(imp2.index).index("funding_z") + 1, list(imp2.index).index("adv") + 1, len(imp2)))

# ---- and inside the mechanism corner it was never told about ------------------------------------
fz, ad = X.funding_z.values, X.adv.values
corner = ((fz < -1.5) & (ad > 1.0))[va]
print("\nInside the squeeze corner (never named to the model), validation:")
print("   truth      long {:.1f}%  short {:.1f}%   (of resolved)".format(
    (lab[va][corner & res_va] == 1).mean() * 100, (lab[va][corner & res_va] == -1).mean() * 100))
print("   model      says long {:.1f}%   mean P(long) {:.4f}   vs {:.4f} everywhere else".format(
    (best2["side"][corner] == 1).mean() * 100, best2["p"][corner].mean(), best2["p"][~corner].mean()))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
R2 = pd.DataFrame([{k: r[k] for k in ("depth", "mult", "auc", "net")} for r in RES2])
for m_, col, lb in ((1, PAL[0], "1x avgU"), (3, PAL[3], "3x avgU")):
    s = R2[R2["mult"] == m_]
    a.plot(s.depth, s.auc, "o-", color=col, label=lb)
a.axhline(0.5, color=GRAY, ls="--", lw=1.0, label="coin flip")
a.axhline(0.5588, color="k", ls=":", lw=1.2, label="rung 2 (3-class)")
a.set_xlabel("max_depth")
a.set_ylabel("directional AUC (val)")
a.set_title("rung 2b: direction only, move-size weighted")
a.legend(fontsize=7)
a = ax[1]
thrs = np.linspace(.50, .62, 25)
nets, ns = [], []
for th in thrs:
    g, nt = econ(best2["side"], best2["conf"], th)
    nets.append(nt.mean() if len(nt) >= 10 else np.nan)
    ns.append(len(nt))
a.plot(thrs, nets, color=PAL[0], lw=1.8)
a.axhline(0, color=GRAY, lw=1.0, ls="--")
a.set_xlabel("min confidence")
a.set_ylabel("net bp / trade")
a.set_title("net edge vs selectivity")
a2 = a.twinx()
a2.plot(thrs, ns, color=GRAY, lw=1.0, alpha=.5)
a2.set_ylabel("trades", color=GRAY, fontsize=8)
a = ax[2]
iv = imp2.sort_values().tail(12)
a.barh(np.arange(len(iv)), iv.values,
       color=[PAL[7] if k in ("funding_z", "adv") else PAL[0] for k in iv.index])
a.set_yticks(np.arange(len(iv)))
a.set_yticklabels(iv.index, fontsize=7)
a.axvline(0, color=GRAY, lw=.8)
a.set_title("importance, binary + weighted\nhighlighted = #045 rule inputs", fontsize=9)
cellplot(fig, 4, "binary_weighted")
