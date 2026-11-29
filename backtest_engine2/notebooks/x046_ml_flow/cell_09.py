# === #046 Cell 9 — REBUILD THE LABEL AS NET-OF-COST PROFITABILITY (user's critique, 2026-09-02) ===
# The defect, quantified in _q_labelgap.py: the old label asked "did price move a FULL 1 vol (~200bp)
# in 12h?". The question we care about is "would a trade opened here have cleared the ~10bp toll?".
# Cost is only 7.4% of a typical 12h move, so the old barrier demanded a move 20x larger than the one
# that actually pays. The two labels DISAGREE on 21% of bars, and 99.9% of the disagreements are bars
# the old label called flat/short that were profitable longs.
#
# Worse, the binary model TRAINED on barrier-touched bars only but TRADED every bar. On test:
#     barrier touched (trained on)  419 trades  net +11.08 bp
#     timed out       (never seen)  248 trades  net -26.33 bp
#     blended                       667 trades  net  -2.83 bp
# The model was not the problem. The label was.
#
# NEW LABEL - the thing we actually want, with the toll baked in. Fixed 12h hold (what we trade):
#     gross_long = 12h forward return;  cost = commission + spread + swap for rollovers ACTUALLY crossed
#     +1  long clears the toll        gross_long >  cost
#     -1  short clears the toll       gross_long < -cost
#      0  move too small either way   |gross_long| <= cost      <- a genuine "stay out", not "no big move"
# NEW FEATURE - `cost_bp_now`: the round-trip cost a trade opened at this bar would pay. Knowable at t
# (the rollover schedule is deterministic) and it is exactly what the model could not see before:
# timed-out trades pay 12.5bp because a full 12h hold ALWAYS crosses a rollover; barrier trades pay 8.4.
import numpy as np, pandas as pd, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

H = 144
n = len(X)
ar = np.arange(n)
tend9 = np.minimum(ar + H, n - 1)                      # fixed 12h hold - no barrier
fwd9 = lcp[tend9] - lcp                                # log return over the hold
cost9 = COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[tend9] - cum_r)   # bp, bar-specific
g9 = fwd9 * 1e4
lab9 = np.where(g9 > cost9, 1, np.where(g9 < -cost9, -1, 0)).astype(np.int8)

Xc = X.copy()
Xc["cost_bp_now"] = cost9                              # the new feature
valid9 = Xc.notna().all(axis=1).values & (ar + H < n)
print("NEW LABEL, fixed {}h hold, cost baked in:".format(H * 5 // 60))
for v, nm in ((1, "long clears toll"), (-1, "short clears toll"), (0, "too small - stay out")):
    print("   {:>2} {:<22}{:>8.1f}%".format(v, nm, (lab9[valid9] == v).mean() * 100))
print("   cost per bar: mean {:.2f} bp  min {:.2f}  max {:.2f}   (varies with rollover crossings)".format(
    cost9[valid9].mean(), cost9[valid9].min(), cost9[valid9].max()))

# uniqueness / splits for the fixed-horizon label
conc = np.zeros(n + 2)
vi = np.where(valid9)[0]
np.add.at(conc, vi + 1, 1)
np.add.at(conc, tend9[vi] + 1, -1)
conc = np.cumsum(conc)[:n]
inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1e-9), 0.0)
cs = np.r_[0.0, np.cumsum(inv)]
uniq9 = (cs[np.minimum(tend9 + 1, n)] - cs[ar + 1]) / np.maximum(tend9 - ar, 1)
B1, B2 = np.datetime64("2023-03-01"), np.datetime64("2024-01-01")
raw = np.select([t < B1, t < B2], [0, 1], default=2)
keep = valid9.copy()
for b in (B1, B2):
    keep &= ~((t < b) & (t[tend9] >= b))
    s0 = int(np.searchsorted(t, b))
    keep[s0:s0 + 288] = False
split9 = np.where(keep, raw, -1)
tr9, va9 = split9 == 0, split9 == 1
print("   train {:,} rows  N_eff {:,.0f}   |   val {:,} rows  N_eff {:,.0f}".format(
    int(tr9.sum()), tr9.sum() * uniq9[tr9].mean(), int(va9.sum()), va9.sum() * uniq9[va9].mean()))

# train on bars where a side clears the toll; class 0 is implied by low confidence (AFML 4.6)
act_tr = tr9 & (lab9 != 0)
ytr9 = (lab9[act_tr] == 1).astype(int)
w9 = uniq9[act_tr] / uniq9[act_tr].mean()
Xtr9, Xva9 = Xc.values[act_tr], Xc.values[va9]
act_va = (lab9 != 0)[va9]
yva9 = (lab9[va9][act_va] == 1).astype(int)


def econ9(p, thr):
    side = np.where(p >= .5, 1, -1)
    conf = np.maximum(p, 1 - p)
    idx = np.where(va9)[0]
    busy, rows = -1, []
    for i, gi in enumerate(idx):
        if conf[i] < thr or gi <= busy:
            continue
        e = tend9[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side[i]
        rows.append((gr, gr - cost9[gi], lab9[gi] != 0))
        busy = e
    if len(rows) < 10:
        return None
    d = pd.DataFrame(rows, columns=["gross", "net", "tradeable"])
    yrs = (t[va9][-1] - t[va9][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(41)
    bs = np.array([rng.choice(d.net.values, len(d), replace=True).mean() for _ in range(3000)])
    return dict(n=len(d), hit=(d.gross > 0).mean() * 100, gross=d.gross.mean(), net=d.net.mean(),
                sh=d.net.mean() / d.net.std() * np.sqrt(len(d) / yrs), p=(bs > 0).mean())


sc9 = StandardScaler().fit(Xtr9)
MODELS = [("logistic", LogisticRegression(C=0.3, max_iter=4000), True),
          ("forest depth 1", RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13,
                                                    min_samples_leaf=5, max_samples=min(float(uniq9[act_tr].mean()) * 3, .99),
                                                    random_state=7, n_jobs=-1), False),
          ("forest depth 8", RandomForestClassifier(n_estimators=1000, max_depth=8, max_features=13,
                                                    min_samples_leaf=5, max_samples=min(float(uniq9[act_tr].mean()) * 3, .99),
                                                    random_state=7, n_jobs=-1), False)]
print("\n" + "=" * 100)
print("NEW LABEL vs OLD LABEL - validation, identical cost accounting")
print("=" * 100)
print("{:<18}{:>9}{:>9}{:>9}{:>11}{:>11}{:>9}{:>9}".format(
    "model", "AUC", "trades", "hit %", "gross bp", "net bp", "Sharpe", "P(>0)"))
BEST = None
for nm, m, scale in MODELS:
    m.fit(sc9.transform(Xtr9) if scale else Xtr9, ytr9, sample_weight=w9)
    p = m.predict_proba(sc9.transform(Xva9) if scale else Xva9)[:, 1]
    a_ = roc_auc_score(yva9, p[act_va])
    e = econ9(p, 0.0)
    print("{:<18}{:>9.4f}{:>9}{:>8.2f}%{:>11.2f}{:>+11.2f}{:>9.2f}{:>9.3f}".format(
        nm, a_, e["n"], e["hit"], e["gross"], e["net"], e["sh"], e["p"]))
    if BEST is None or e["net"] > BEST[1]["net"]:
        BEST = (nm, e, p)
print("\nOLD LABEL for comparison (same val window, all trades):")
print("{:<18}{:>9}{:>9}{:>9}{:>11}{:>11}".format("forest depth 8", "0.5658", "980", "-", "6.57", "-3.35"))

nm, e, p = BEST
print("\nbest by net: {}   -> confidence sweep".format(nm))
print("{:>10}{:>9}{:>9}{:>11}{:>11}{:>9}{:>9}".format("min conf", "trades", "hit %", "gross bp", "net bp", "Sharpe", "P(>0)"))
for q in (0.0, .50, .75, .90):
    thr = 0.0 if q == 0 else float(np.quantile(np.maximum(p, 1 - p), q))
    r = econ9(p, thr)
    if r:
        print("{:>10.4f}{:>9}{:>8.2f}%{:>11.2f}{:>+11.2f}{:>9.2f}{:>9.3f}".format(
            thr, r["n"], r["hit"], r["gross"], r["net"], r["sh"], r["p"]))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
a = ax[0]
old = np.array([26.8, 100 - 26.8 - 47.8 + 26.8, 0])
lb = ["long", "short", "stay out"]
newv = [(lab9[valid9] == v).mean() * 100 for v in (1, -1, 0)]
a.bar(np.arange(3) - .2, [26.8, 25.8, 47.4], .4, color=GRAY, label="old (barrier)")
a.bar(np.arange(3) + .2, newv, .4, color=PAL[0], label="new (net-of-cost)")
a.set_xticks(np.arange(3))
a.set_xticklabels(lb)
a.set_ylabel("% of bars")
a.set_title("what the answer key says")
a.legend(fontsize=8)
a = ax[1]
qs = np.linspace(0, .95, 20)
nets = []
for q in qs:
    thr = 0.0 if q == 0 else float(np.quantile(np.maximum(p, 1 - p), q))
    r = econ9(p, thr)
    nets.append(r["net"] if r else np.nan)
a.plot(qs * 100, nets, color=PAL[0], lw=1.8, label="new label")
a.axhline(0, color="k", lw=1.0)
a.axhline(-3.35, color=GRAY, ls="--", lw=1.4, label="old label, all trades")
a.set_xlabel("confidence percentile cut")
a.set_ylabel("net bp / trade (val)")
a.set_title("net edge vs selectivity")
a.legend(fontsize=8)
cellplot(fig, 11, "netcost_label")
