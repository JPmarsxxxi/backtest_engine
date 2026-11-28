# Full readout at the TOP-10% cut - the threshold Cell 8 originally pre-registered and that I
# silently switched away from in Cell 11. Both thresholds now reported side by side; we are looking
# at two cuts after seeing both test results, which weakens BOTH. Stated, not hidden.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

tr9, va9, te9 = split9 == 0, split9 == 1, split9 == 2
act = tr9 & (lab9 != 0)
w = uniq9[act] / uniq9[act].mean()
rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                            max_samples=min(float(uniq9[act].mean()) * 3, .99),
                            random_state=7, n_jobs=-1).fit(Xc.values[act], (lab9[act] == 1).astype(int),
                                                           sample_weight=w)
p_va = rf.predict_proba(Xc.values[va9])[:, 1]
p_te = rf.predict_proba(Xc.values[te9])[:, 1]
cv, ct = np.maximum(p_va, 1 - p_va), np.maximum(p_te, 1 - p_te)
side = np.where(p_te >= .5, 1, -1)
fz, ad = X.funding_z.values, X.adv.values


def full(name, msk, sd, take, cap=10000.0):
    idx = np.where(msk)[0]
    busy, gg, nn = -1, [], []
    for i, gi in enumerate(idx):
        if not take[i] or gi <= busy:
            continue
        e = tend9[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * sd[i]
        gg.append(gr)
        nn.append(gr - cost9[gi])
        busy = e
    gg, nn = np.array(gg), np.array(nn)
    if len(nn) < 3:
        return None
    eq = cap * np.cumprod(1 + nn / 1e4)
    dd = (eq / np.maximum.accumulate(np.r_[cap, eq])[1:] - 1).min()
    yrs = (t[msk][-1] - t[msk][0]) / np.timedelta64(365, "D")
    rng = np.random.default_rng(71)
    bs = np.array([rng.choice(nn, len(nn), replace=True).mean() for _ in range(20000)])
    wn, ls = gg[gg > 0], gg[gg <= 0]
    be = (abs(ls.mean()) + nn.mean() * 0 + (gg.mean() - nn.mean())) / (wn.mean() + abs(ls.mean()))
    return dict(name=name, n=len(nn), hit=(gg > 0).mean() * 100, bp=nn.mean(),
                tot=(eq[-1] / cap - 1) * 100, pnl=eq[-1] - cap,
                sh=nn.mean() / nn.std() * np.sqrt(len(nn) / yrs), dd=dd * 100,
                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=(bs > 0).mean(), be=be * 100)


R = []
for q, tag in ((.90, "top-10%  (Cell 8's cut)"), (.75, "top-25%  (Cell 11's cut)")):
    thr = float(np.quantile(cv, q))
    R.append(full("MODEL " + tag, te9, side, ct >= thr))
R.append(full("RULE   (real 12h hold)", te9, np.ones(te9.sum(), int), ((fz < -1.5) & (ad > 1.0))[te9]))

print("=" * 116)
print("TEST SPLIT, $10,000, 1x notional per trade - thresholds frozen from VALIDATION")
print("=" * 116)
print("{:<30}{:>7}{:>8}{:>10}{:>9}{:>10}{:>8}{:>9}{:>20}{:>7}".format(
    "candidate", "trades", "hit %", "bp/trade", "total %", "$ P&L", "Sharpe", "maxDD %", "95% CI bp", "P(>0)"))
for r in R:
    if r is None:
        continue
    print("{:<30}{:>7}{:>7.2f}%{:>10.2f}{:>+9.2f}{:>+10,.0f}{:>8.2f}{:>9.2f}{:>20}{:>7.3f}".format(
        r["name"], r["n"], r["hit"], r["bp"], r["tot"], r["pnl"], r["sh"], r["dd"],
        "[{:+.1f}, {:+.1f}]".format(r["lo"], r["hi"]), r["p"]))

print("\nagainst the bar I set (net>0 AND P>=0.90):")
for r in R:
    if r:
        print("   {:<30} net {:+.2f}  P {:.3f}  -> {}".format(
            r["name"], r["bp"], r["p"], "PASS" if (r["bp"] > 0 and r["p"] >= .90) else "FAIL"))
print("\nFTMO 10% static loss limit at 1x notional:")
for r in R:
    if r:
        print("   {:<30} maxDD {:>6.2f}%  -> {}".format(
            r["name"], r["dd"], "fits" if abs(r["dd"]) < 10 else "BREACHES"))
