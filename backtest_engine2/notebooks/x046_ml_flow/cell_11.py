# === #046 Cell 11 — the NET-OF-COST model on the BTC test split ===
# CONTAMINATION, STATED UP FRONT: the label redesign in Cell 9 was motivated by _q_labelgap, which
# measured the barrier/timed-out split ON TEST (+11.08 vs -26.33). So this model's DESIGN saw test
# data. This is therefore NOT a clean one-shot. It is run because:
#   (a) contamination biases toward PASSING, so a FAIL here is strong evidence and cannot be excused;
#   (b) the same defect was visible on validation (+6.77 vs -19.12), so the design did not require test;
#   (c) it is the only BTC data left, and no read at all is worse than a discounted read.
# Interpret a pass weakly. Interpret a fail at face value.
#
# FROZEN FROM VALIDATION, not chosen here: model = forest depth 1 (Cell 9's best by net), and the
# confidence threshold = validation's 75th percentile, the cut that produced +17.78 bp / P 0.965.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

tr9, va9, te9 = split9 == 0, split9 == 1, split9 == 2
act = tr9 & (lab9 != 0)
Xtr, ytr = Xc.values[act], (lab9[act] == 1).astype(int)
w = uniq9[act] / uniq9[act].mean()
rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                            max_samples=min(float(uniq9[act].mean()) * 3, .99),
                            random_state=7, n_jobs=-1).fit(Xtr, ytr, sample_weight=w)

p_va = rf.predict_proba(Xc.values[va9])[:, 1]
THR = float(np.quantile(np.maximum(p_va, 1 - p_va), 0.75))          # FROZEN from validation
p_te = rf.predict_proba(Xc.values[te9])[:, 1]
print("frozen from validation: forest depth 1, confidence threshold {:.6f}".format(THR))
print("test window {} -> {}   rows {:,}   N_eff {:,.0f}\n".format(
    str(t[te9][0])[:10], str(t[te9][-1])[:10], int(te9.sum()), te9.sum() * uniq9[te9].mean()))


def readout(name, p, msk, thr):
    side = np.where(p >= .5, 1, -1)
    conf = np.maximum(p, 1 - p)
    idx = np.where(msk)[0]
    busy, gg, nn = -1, [], []
    for i, gi in enumerate(idx):
        if conf[i] < thr or gi <= busy:
            continue
        e = tend9[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        gg.append(gr)
        nn.append(gr - cost9[gi])
        busy = e
    if len(gg) < 5:
        return None
    gg, nn = np.array(gg), np.array(nn)
    yrs = (t[msk][-1] - t[msk][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(61)
    bs = np.array([rng.choice(nn, len(nn), replace=True).mean() for _ in range(10000)])
    wn, ls = gg[gg > 0], gg[gg <= 0]
    return dict(name=name, n=len(gg), hit=(gg > 0).mean() * 100, gross=gg.mean(), net=nn.mean(),
                sh=nn.mean() / nn.std() * np.sqrt(len(nn) / yrs),
                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=(bs > 0).mean(),
                win=wn.mean() if len(wn) else np.nan, loss=ls.mean() if len(ls) else np.nan)


R = [readout("VAL  top-25% (what we saw)", p_va, va9, THR),
     readout("TEST top-25% (frozen thr)", p_te, te9, THR),
     readout("TEST all trades", p_te, te9, 0.0)]
print("=" * 104)
print("NET-OF-COST MODEL ON THE BTC TEST SPLIT")
print("=" * 104)
print("{:<30}{:>8}{:>9}{:>10}{:>10}{:>9}{:>20}{:>8}".format(
    "", "trades", "hit %", "gross bp", "net bp", "Sharpe", "95% CI net", "P(>0)"))
for r in R:
    if r is None:
        continue
    print("{:<30}{:>8}{:>8.2f}%{:>10.2f}{:>+10.2f}{:>9.2f}{:>20}{:>8.3f}".format(
        r["name"], r["n"], r["hit"], r["gross"], r["net"], r["sh"],
        "[{:+.1f}, {:+.1f}]".format(r["lo"], r["hi"]), r["p"]))

print("\ntest AUC {:.4f}   (val was {:.4f})".format(
    roc_auc_score((lab9[te9][(lab9 != 0)[te9]] == 1).astype(int), p_te[(lab9 != 0)[te9]]),
    roc_auc_score((lab9[va9][(lab9 != 0)[va9]] == 1).astype(int), p_va[(lab9 != 0)[va9]])))

print("\nsame bar as the earlier one-shot: net > 0 AND P(net>0) >= 0.90")
r = R[1]
print("   net {:+.2f}   P {:.3f}   ->  {}".format(
    r["net"], r["p"], "PASS" if (r["net"] > 0 and r["p"] >= 0.90) else "FAIL"))
print("\n   earlier one-shot, for comparison:")
print("     logistic top-decile (old label)  net  -2.44  P 0.408  FAIL")
print("     #045 hand-written rule           net +11.86  P 0.662  FAIL")

print("\nconfidence ladder on TEST (thresholds from VALIDATION quantiles, not chosen here):")
print("{:>12}{:>9}{:>9}{:>11}{:>9}".format("val pctile", "trades", "hit %", "net bp", "P(>0)"))
for q in (0.0, .50, .75, .90):
    th = 0.0 if q == 0 else float(np.quantile(np.maximum(p_va, 1 - p_va), q))
    rr = readout("x", p_te, te9, th)
    if rr:
        print("{:>12.2f}{:>9}{:>8.2f}%{:>+11.2f}{:>9.3f}".format(q, rr["n"], rr["hit"], rr["net"], rr["p"]))
