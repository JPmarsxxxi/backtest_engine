# === #046 Cell 6 — HYPERPARAMETER SEARCH, 80 random configs, tuned on validation ===
# Every grid so far hit a boundary: the 3-class curve was still rising at depth 8 (top of grid) and
# the direction curve was still rising at depth 3 (bottom of grid). Neither optimum was bracketed.
# So: search properly instead of poking.
#
# PRE-REGISTERED before the run:
#   selection metric = directional AUC on VALIDATION, resolved rows only.
#   Randomised search (Bergstra & Bengio beats grid at equal budget), 80 draws, seed 11.
#   n_estimators fixed at 300 - for a forest more trees is monotonically non-worse, so it is not a
#   tuning axis, just compute.
#   TEST SPLIT IS NOT TOUCHED.
#
# HONESTY REQUIREMENT, also pre-registered: report the DISTRIBUTION of all 80, the marginal effect
# of each parameter, and the gap between best and median. A best-of-80 is a selected maximum and
# DSR will charge us for all 80. If the spread is flat, the winner is luck, not tuning.
import numpy as np, pandas as pd, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

tr, va = split == 0, split == 1
res_tr = tr & (lab != 0)
Xtr_b, ytr_b = X.values[res_tr], (lab[res_tr] == 1).astype(int)
Xva_b = X.values[va]
res_va = (lab != 0)[va]
yva_b = (lab[va][res_va] == 1).astype(int)
u_tr, f_tr = uniq[res_tr], np.abs(fwd[res_tr])
avgU_b = float(u_tr.mean())
NF = X.shape[1]

SPACE = dict(
    max_depth=[1, 2, 3, 4, 6, 8, 12, None],
    max_features=[2, 4, 8, 13, NF],
    min_samples_leaf=[5, 25, 100, 400],
    ms_mult=[1, 3, 10],
    w_p=[0, 1],                       # 0 = uniqueness only, 1 = uniqueness x |return|
)
rng = np.random.default_rng(11)
seen, CFG = set(), []
while len(CFG) < 80:
    c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
    key = tuple(str(c[k]) for k in SPACE)
    if key in seen:
        continue
    seen.add(key)
    CFG.append(c)
print("searching {} configs over {} axes ...".format(len(CFG), len(SPACE)), flush=True)

W = {p: (u_tr * f_tr ** p) / (u_tr * f_tr ** p).mean() for p in (0, 1)}
rows, t0 = [], time.time()
for i, c in enumerate(CFG):
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=c["max_depth"], max_features=c["max_features"],
        min_samples_leaf=c["min_samples_leaf"], max_samples=min(avgU_b * c["ms_mult"], 0.99),
        bootstrap=True, random_state=7, n_jobs=-1)
    rf.fit(Xtr_b, ytr_b, sample_weight=W[c["w_p"]])
    pa = rf.predict_proba(Xva_b)[:, 1]
    auc = roc_auc_score(yva_b, pa[res_va])
    side = np.where(pa >= .5, 1, -1)
    conf = np.maximum(pa, 1 - pa)
    ok = (np.sign(fwd[va][res_va]) == side[res_va]).astype(float)
    rows.append(dict(**c, auc=auc, r_cc=np.corrcoef(conf[res_va], ok)[0, 1],
                     spread=float(pa.max() - pa.min())))
    if (i + 1) % 20 == 0:
        print("  {}/{}  {:.1f} min  best AUC so far {:.4f}".format(
            i + 1, len(CFG), (time.time() - t0) / 60, max(r["auc"] for r in rows)), flush=True)

R = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
R.to_parquet("hpsearch.parquet")
print("\ndone in {:.1f} min\n".format((time.time() - t0) / 60))

print("=" * 100)
print("DISTRIBUTION OF ALL {} - is there structure, or is the winner luck?".format(len(R)))
print("=" * 100)
print("  AUC   best {:.4f}   p90 {:.4f}   median {:.4f}   p10 {:.4f}   worst {:.4f}   sd {:.4f}".format(
    R.auc.max(), R.auc.quantile(.9), R.auc.median(), R.auc.quantile(.1), R.auc.min(), R.auc.std()))
print("  best-minus-median = {:+.4f}   ({:.1f} sd above the median config)".format(
    R.auc.max() - R.auc.median(), (R.auc.max() - R.auc.median()) / R.auc.std()))
print("  configs beating a coin flip (AUC>0.50): {} of {}".format(int((R.auc > .5).sum()), len(R)))

print("\n" + "=" * 100)
print("MARGINAL EFFECT OF EACH KNOB - mean AUC by level. flat column = that knob does nothing.")
print("=" * 100)
for k in SPACE:
    g = R.groupby(R[k].astype(str)).auc.agg(["mean", "count"]).sort_values("mean", ascending=False)
    print("  {:<18}".format(k) + "   ".join(
        "{}={:.4f}(n{})".format(i, r["mean"], int(r["count"])) for i, r in g.iterrows()))

print("\n" + "=" * 100)
print("TOP 10")
print("=" * 100)
print(R.head(10).to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))
print("\nBOTTOM 5")
print(R.tail(5).to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
a.hist(R.auc, bins=25, color=PAL[0], alpha=.85)
a.axvline(.5, color="k", ls="--", lw=1.3, label="coin flip")
a.axvline(R.auc.max(), color=PAL[7], lw=2, label="best {:.4f}".format(R.auc.max()))
a.axvline(R.auc.median(), color=GRAY, lw=1.5, label="median {:.4f}".format(R.auc.median()))
a.set_xlabel("validation directional AUC")
a.set_title("all {} configs".format(len(R)))
a.legend(fontsize=7)
a = ax[1]
dd = R.copy()
dd["d"] = dd.max_depth.apply(lambda v: 20 if v is None else v)
g = dd.groupby("d").auc.agg(["mean", "min", "max"])
a.plot(g.index, g["mean"], "o-", color=PAL[0], label="mean")
a.fill_between(g.index, g["min"], g["max"], color=PAL[0], alpha=.18, label="range")
a.axhline(.5, color="k", ls="--", lw=1.0)
a.set_xlabel("max_depth  (20 = None/unlimited)")
a.set_ylabel("val AUC")
a.set_title("was the curve still rising?")
a.legend(fontsize=7)
a = ax[2]
g2 = R.groupby("max_features").auc.mean()
a.bar(np.arange(len(g2)), g2.values, color=PAL[3])
a.set_xticks(np.arange(len(g2)))
a.set_xticklabels([str(i) for i in g2.index])
a.axhline(.5, color="k", ls="--", lw=1.0)
a.set_xlabel("max_features (of 19)")
a.set_ylabel("mean val AUC")
a.set_title("features considered per split")
cellplot(fig, 6, "hyperparam_search")
