# === #046 Cell 3 — RUNG 2: RANDOM FOREST (shallow, bagged) on the identical sample ===
# Model choice is derived, not assumed:
#   AFML 6.6 - "in financial applications bagging is generally preferable to boosting. Bagging
#   addresses overfitting, while boosting addresses underfitting. Overfitting is often a greater
#   concern... because of the low signal-to-noise ratio."  -> forest, not GBM, as the main candidate.
#   GKX 14   - "Random forests generally estimate shallow trees, with one to five layers on average."
#   AFML 4.5 - overlapping labels break the bootstrap: "we could sample only a fraction
#   out['tW'].mean() of the observations... max_samples=out['tW'].mean() ... we enforce that the
#   in-bag observations are not sampled at a frequency much higher than their uniqueness."
#   (The book notes RF lacked max_samples in 2018; modern sklearn has it, so we apply it directly.)
#
# PRE-REGISTERED GRID, 6 fits: max_depth {3,5,8} x max_samples {1x, 3x avgU}. leaf fixed at 25,
# 500 trees, sqrt features. Declared before running; nothing added afterwards.
# Same rows, same splits, same uniqueness weights as Cell 2 -> the comparison is like-for-like.
import numpy as np, pandas as pd, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix
from sklearn.inspection import permutation_importance

assert "split" in dir() and X.shape[1] == 19, "run Cell 2 first"
tr, va = split == 0, split == 1
Xtr_r, Xva_r = X.values[tr], X.values[va]
Ltr, Lva = lab[tr], lab[va]
wtr = uniq[tr]
avgU = float(uniq[tr].mean())
maj = pd.Series(Ltr).value_counts().idxmax()
maj_acc = (Lva == maj).mean()
prior = np.array([(Ltr == c).mean() for c in (-1, 0, 1)])
ll_null = log_loss(Lva, np.tile(prior, (len(Lva), 1)), labels=[-1, 0, 1])
print("train {:,} rows  avgU {:.5f}  -> max_samples 1x = {:,.0f} rows/tree, 3x = {:,.0f}".format(
    int(tr.sum()), avgU, tr.sum() * avgU, tr.sum() * avgU * 3))
print("null log-loss {:.5f}   majority-class accuracy {:.4f}\n".format(ll_null, maj_acc))


def econ(side_all, conf, thr):
    """non-overlapping trades on val, FTMO costs. identical accounting to Cell 2(c)."""
    vidx = np.where(va)[0]
    busy, rows = -1, []
    for i, gi in enumerate(vidx):
        if side_all[i] == 0 or conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        g = (lcp[e] - lcp[gi]) * 1e4 * side_all[i]
        rows.append(g - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    if len(rows) < 5:
        return len(rows), np.nan, np.nan, np.nan
    nb = np.array(rows)
    yrs = (t[va][-1] - t[va][0]) / np.timedelta64(365, "D")
    return len(nb), nb.mean() + COMM_RT + SPREAD_RT, nb.mean(), nb.mean() / nb.std() * np.sqrt(len(nb) / yrs)


print("{:>7}{:>10}{:>12}{:>13}{:>11}{:>10}{:>10}{:>10}{:>9}".format(
    "depth", "max_smp", "log-loss", "McFadden R2", "accuracy", "vs maj", "trades", "gross bp", "net bp"))
RES, best = [], None
for depth in (3, 5, 8):
    for mult in (1, 3):
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=500, max_depth=depth, min_samples_leaf=25,
                                    max_features="sqrt", max_samples=min(avgU * mult, 0.99),
                                    bootstrap=True, random_state=7, n_jobs=-1)
        rf.fit(Xtr_r, Ltr, sample_weight=wtr)
        pp = rf.predict_proba(Xva_r)
        ll = log_loss(Lva, pp, labels=list(rf.classes_))
        acc = accuracy_score(Lva, rf.predict(Xva_r))
        side = np.array(list(rf.classes_))[pp.argmax(1)]
        ntr, gr, nt, sh = econ(side, pp.max(1), 0.0)
        RES.append(dict(depth=depth, mult=mult, ll=ll, mcf=1 - ll / ll_null, acc=acc,
                        n=ntr, gross=gr, net=nt, sh=sh, rf=rf, pp=pp))
        print("{:>7}{:>10}{:>12.5f}{:>13.4f}{:>11.4f}{:>+10.4f}{:>10}{:>10.2f}{:>+9.2f}".format(
            depth, "{}x".format(mult), ll, 1 - ll / ll_null, acc, acc - maj_acc, ntr,
            gr if np.isfinite(gr) else np.nan, nt if np.isfinite(nt) else np.nan))
        if best is None or ll < best["ll"]:
            best = RES[-1]

print("\nbest by validation log-loss: depth {} / max_samples {}x  (McFadden R2 {:+.4f})".format(
    best["depth"], best["mult"], best["mcf"]))

print("\n{:>12}{:>9}{:>12}{:>11}{:>10}".format("min conf", "trades", "gross bp", "net bp", "Sharpe"))
for thr in (0.0, 0.40, 0.50, 0.60):
    ntr, gr, nt, sh = econ(np.array(list(best["rf"].classes_))[best["pp"].argmax(1)],
                           best["pp"].max(1), thr)
    if not np.isfinite(gr):
        print("{:>12.2f}{:>9}   -- too few trades --".format(thr, ntr))
    else:
        print("{:>12.2f}{:>9}{:>12.2f}{:>+11.2f}{:>10.2f}".format(thr, ntr, gr, nt, sh))

# ---- AFML ch8: does it REDISCOVER the rule? permutation importance on VALIDATION ---------------
rng = np.random.default_rng(0)
sub = rng.choice(np.arange(va.sum()), size=min(20000, va.sum()), replace=False)
t0 = time.time()
pi = permutation_importance(best["rf"], Xva_r[sub], Lva[sub], n_repeats=5,
                            scoring="neg_log_loss", random_state=0, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=list(X.columns)).sort_values(ascending=False)
print("\nPERMUTATION IMPORTANCE on validation ({:,} rows, 5 repeats, {:.0f}s) - "
      "the corroboration check:".format(len(sub), time.time() - t0))
print("  does a model given 19 features and told nothing rank #045's two (funding_z, adv) at the top?")
for k, v in imp.head(8).items():
    print("    {:<16}{:+.6f}{}".format(k, v, "   <- #045 rule input" if k in ("funding_z", "adv") else ""))
print("    ...")
print("    #045 inputs rank: funding_z #{}, adv #{} of {}".format(
    list(imp.index).index("funding_z") + 1, list(imp.index).index("adv") + 1, len(imp)))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
R = pd.DataFrame([{k: r[k] for k in ("depth", "mult", "mcf", "net")} for r in RES])
for m_, col, lab_ in ((1, PAL[0], "1x avgU"), (3, PAL[3], "3x avgU")):
    s = R[R["mult"] == m_]
    a.plot(s.depth, s.mcf, "o-", color=col, label=lab_)
a.axhline(0, color=GRAY, lw=1.0, ls="--")
a.set_xlabel("max_depth")
a.set_ylabel("McFadden R2 (val)")
a.set_title("rung 2: does capacity buy anything?")
a.legend(fontsize=8)
a = ax[1]
cm = confusion_matrix(Lva, best["rf"].predict(Xva_r), labels=[-1, 0, 1], normalize="true")
im = a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        a.text(j, i, "{:.2f}".format(cm[i, j]), ha="center", va="center",
               color="white" if cm[i, j] > .5 else "black", fontsize=9)
a.set_xticks(range(3))
a.set_xticklabels(["short", "flat", "long"])
a.set_yticks(range(3))
a.set_yticklabels(["short", "flat", "long"])
a.set_xlabel("predicted")
a.set_ylabel("actual")
a.set_title("forest, row-normalised")
a = ax[2]
iv = imp.sort_values().tail(12)
a.barh(np.arange(len(iv)), iv.values,
       color=[PAL[7] if k in ("funding_z", "adv") else PAL[0] for k in iv.index])
a.set_yticks(np.arange(len(iv)))
a.set_yticklabels(iv.index, fontsize=7)
a.axvline(0, color=GRAY, lw=.8)
a.set_title("permutation importance (val)\nhighlighted = #045 rule inputs", fontsize=9)
cellplot(fig, 3, "random_forest")
