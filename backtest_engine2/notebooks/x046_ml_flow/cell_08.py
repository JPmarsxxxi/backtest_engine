# === #046 Cell 8 — THE TEST SPLIT. ONE SHOT. 2024-01-01 -> 2024-07-31. ===
# ============================================================================================
# PRE-REGISTERED BEFORE THIS FILE WAS RUN. Nothing below is chosen using test data.
#
# MODEL A (primary)  logistic regression, 19 features, C selected on VALIDATION, fit on TRAIN
#                    ONLY (the exact model that was validated - no refit on train+val, because
#                    that would be a different model than the one we measured).
#                    sample_weight = uniqueness (w_p = 0, per the 80-config search).
#                    scaler fitted on TRAIN. side = P(long) >= 0.5.
#                    CONFIDENCE THRESHOLD = the 90th percentile of confidence measured on
#                    VALIDATION, frozen and carried over. Test does not get to pick it.
#
# MODEL B (benchmark) #045's hand-written rule, funding_z < -1.5 AND adv > 1.0. No parameters
#                    fitted here at all. This is the thing the ML pass has to beat.
#
# PASS CONDITION     net bp per trade > 0  AND  bootstrap P(net > 0) >= 0.90.
#                    Both models reported regardless of outcome. No re-runs, no variants, no
#                    second threshold. If it fails, it fails and that is the result.
#
# Accounting identical to every previous cell: non-overlapping trades, FTMO tolls
# (commission 6.50 bp round trip + spread 0.15 + 30%/yr swap per rollover crossed, x3 Friday).
# ============================================================================================
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

tr, va, te = split == 0, split == 1, split == 2
res_tr = tr & (lab != 0)
ytr_b = (lab[res_tr] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()
sc = StandardScaler().fit(X.values[res_tr])
Xtr_s = sc.transform(X.values[res_tr])
Xva_s, Xte_s = sc.transform(X.values[va]), sc.transform(X.values[te])
res_va, res_te = (lab != 0)[va], (lab != 0)[te]
yva_b, yte_b = (lab[va][res_va] == 1).astype(int), (lab[te][res_te] == 1).astype(int)

# --- C chosen on VALIDATION (already-spent data), then frozen -----------------------------------
bestC, bestA = None, -1
for C in (0.0003, 0.003, 0.03, 0.3):
    m = LogisticRegression(C=C, max_iter=4000).fit(Xtr_s, ytr_b, sample_weight=w)
    a_ = roc_auc_score(yva_b, m.predict_proba(Xva_s)[:, 1][res_va])
    if a_ > bestA:
        bestC, bestA, bestM = C, a_, m
p_va = bestM.predict_proba(Xva_s)[:, 1]
conf_va = np.maximum(p_va, 1 - p_va)
THR = float(np.quantile(conf_va, 0.90))          # FROZEN from validation
print("FROZEN FROM VALIDATION:  C = {}   val AUC = {:.4f}   confidence threshold = {:.6f}".format(
    bestC, bestA, THR))
print("test window: {} -> {}   rows {:,}   N_eff {:,.0f}\n".format(
    str(t[te][0])[:10], str(t[te][-1])[:10], int(te.sum()), te.sum() * uniq[te].mean()))

p_te = bestM.predict_proba(Xte_s)[:, 1]
side_A = np.where(p_te >= .5, 1, -1)
conf_A = np.maximum(p_te, 1 - p_te)
fz, ad = X.funding_z.values, X.adv.values
rule_te = ((fz < -1.5) & (ad > 1.0))[te]


def readout(name, side, take):
    tidx = np.where(te)[0]
    busy, g, net = -1, [], []
    for i, gi in enumerate(tidx):
        if not take[i] or gi <= busy:
            continue
        e = tend[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        g.append(gr)
        net.append(gr - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    if len(g) < 3:
        return dict(name=name, n=len(g), fail="too few trades")
    g, net = np.array(g), np.array(net)
    yrs = (t[te][-1] - t[te][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(17)
    bs = np.array([rng.choice(net, len(net), replace=True).mean() for _ in range(10000)])
    w_, l_ = g[g > 0], g[g <= 0]
    be = (abs(l_.mean()) + COMM_RT + SPREAD_RT) / (w_.mean() + abs(l_.mean())) if len(l_) else np.nan
    return dict(name=name, n=len(g), hit=(g > 0).mean() * 100, gross=g.mean(), net=net.mean(),
                win=w_.mean() if len(w_) else np.nan, loss=l_.mean() if len(l_) else np.nan,
                be=be * 100, sh=net.mean() / net.std() * np.sqrt(len(net) / yrs),
                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=(bs > 0).mean())


A = readout("A  logistic, top-decile (frozen thr)", side_A, conf_A >= THR)
B = readout("B  #045 hand-written rule", np.ones(te.sum(), dtype=int), rule_te)
A2 = readout("(ref) logistic, ALL trades", side_A, np.ones(te.sum(), bool))

print("=" * 104)
print("TEST-SET RESULT  -  ONE SHOT, 2024-01-01 to 2024-07-31")
print("=" * 104)
print("{:<38}{:>7}{:>8}{:>10}{:>10}{:>8}{:>20}{:>8}".format(
    "model", "trades", "hit %", "gross bp", "net bp", "Sharpe", "95% CI net", "P(>0)"))
for r in (A, B, A2):
    if "fail" in r:
        print("{:<38}{:>7}   {}".format(r["name"], r["n"], r["fail"]))
        continue
    print("{:<38}{:>7}{:>7.2f}%{:>10.2f}{:>+10.2f}{:>8.2f}{:>20}{:>8.3f}".format(
        r["name"], r["n"], r["hit"], r["gross"], r["net"], r["sh"],
        "[{:+.1f}, {:+.1f}]".format(r["lo"], r["hi"]), r["p"]))

print("\nPRE-REGISTERED PASS CONDITION: net > 0 AND P(net>0) >= 0.90")
for r in (A, B):
    if "fail" in r:
        print("   {:<36} INCONCLUSIVE ({})".format(r["name"], r["fail"]))
        continue
    ok = (r["net"] > 0) and (r["p"] >= 0.90)
    print("   {:<36} net {:+.2f}   P {:.3f}   ->  {}".format(
        r["name"], r["net"], r["p"], "PASS" if ok else "FAIL"))

print("\nfor context, the same models on validation (already-spent, optimistic):")
print("   A logistic top-decile   val: n=259  hit 52.51%  net +13.48  P 0.919")
print("   B #045 rule             val: n=47   hit 59.57%  net +30.14  P 0.932")
print("\ntest AUC (logistic, all resolved rows): {:.4f}   [val was {:.4f}]".format(
    roc_auc_score(yte_b, p_te[res_te]), bestA))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
a = ax[0]
nm = [r["name"] for r in (A, B, A2) if "fail" not in r]
nv = [r["net"] for r in (A, B, A2) if "fail" not in r]
a.barh(np.arange(len(nm)), nv, color=[PAL[0] if v > 0 else PAL[3] for v in nv])
for i, r in enumerate([r for r in (A, B, A2) if "fail" not in r]):
    a.plot([r["lo"], r["hi"]], [i, i], color="k", lw=1.3)
a.axvline(0, color="k", lw=1.0)
a.set_yticks(np.arange(len(nm)))
a.set_yticklabels(nm, fontsize=7)
a.set_xlabel("net bp / trade on TEST (line = 95% CI)")
a.set_title("one shot, 2024-01 to 2024-07")
a = ax[1]
tidx = np.where(te)[0]
for r_, sd, tk, col, lb in ((A, side_A, conf_A >= THR, PAL[0], "A logistic top-decile"),
                            (B, np.ones(te.sum(), dtype=int), rule_te, PAL[7], "B #045 rule")):
    busy, xs, ys, c = -1, [], [], 0.0
    for i, gi in enumerate(tidx):
        if not tk[i] or gi <= busy:
            continue
        e = tend[gi]
        c += (lcp[e] - lcp[gi]) * 1e4 * sd[i] - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi]))
        xs.append(t[te][i])
        ys.append(c)
        busy = e
    a.plot(xs, ys, color=col, lw=1.6, label="{} (n={})".format(lb, len(xs)))
a.axhline(0, color=GRAY, lw=1.0)
a.set_ylabel("cumulative net bp")
a.set_title("test-set equity, in basis points")
a.legend(fontsize=7)
cellplot(fig, 9, "TEST_RESULT")
