# How many live trades would it take to STATISTICALLY establish these edges?
# Uses the actual per-trade net series from the TEST split - real dispersion, not an assumption.
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

te, tr = split == 2, split == 0
res_tr = tr & (lab != 0)
ytr = (lab[res_tr] == 1).astype(int)
w = uniq[res_tr] / uniq[res_tr].mean()


def series(side, take):
    tidx = np.where(te)[0]
    busy, net = -1, []
    for i, gi in enumerate(tidx):
        if not take[i] or gi <= busy:
            continue
        e = tend[gi]
        net.append((lcp[e] - lcp[gi]) * 1e4 * side[i]
                   - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    return np.array(net)


fz, ad = X.funding_z.values, X.adv.values
S = {}
S["rule"] = series(np.ones(te.sum(), int), ((fz < -1.5) & (ad > 1.0))[te])
rf8 = RandomForestClassifier(n_estimators=1000, max_depth=8, max_features=13, min_samples_leaf=5,
                             max_samples=min(float(uniq[res_tr].mean()) * 3, .99),
                             bootstrap=True, random_state=7, n_jobs=-1).fit(X.values[res_tr], ytr, sample_weight=w)
p_te, p_va = rf8.predict_proba(X.values[te])[:, 1], rf8.predict_proba(X.values[split == 1])[:, 1]
thr = float(np.quantile(np.maximum(p_va, 1 - p_va), .90))
S["forest top-decile"] = series(np.where(p_te >= .5, 1, -1), np.maximum(p_te, 1 - p_te) >= thr)

RATE = {"rule": 30 / 7.0, "forest top-decile": 152 / 7.0}    # trades/month observed on the 7-month test
za, zb = stats.norm.ppf(.975), stats.norm.ppf(.80)           # 5% two-sided, 80% power

print("=" * 96)
print("HOW MANY TRADES TO PROVE THE EDGE IS REAL?   (5% two-sided, 80% power)")
print("=" * 96)
print("{:<22}{:>8}{:>10}{:>10}{:>12}{:>14}{:>14}".format(
    "candidate", "n now", "mean bp", "sd bp", "n needed", "at obs. rate", "years"))
for k, v in S.items():
    m, sd = v.mean(), v.std(ddof=1)
    n_req = ((za + zb) * sd / abs(m)) ** 2
    mo = n_req / RATE[k]
    print("{:<22}{:>8}{:>10.2f}{:>10.1f}{:>12,.0f}{:>12.0f} mo{:>14.1f}".format(
        k, len(v), m, sd, n_req, mo, mo / 12))

print("\n" + "=" * 96)
print("FLIP IT: with N trades, what is the SMALLEST edge we could detect?")
print("=" * 96)
print("{:<22}".format("candidate") + "".join("{:>13}".format("n=" + str(n)) for n in (30, 60, 100, 250, 500)))
for k, v in S.items():
    sd = v.std(ddof=1)
    print("{:<22}".format(k) + "".join(
        "{:>+12.1f}bp".format((za + zb) * sd / np.sqrt(n)) for n in (30, 60, 100, 250, 500)))
for k, v in S.items():
    print("   {:<19} observed edge is {:+.2f} bp".format(k, v.mean()))

print("\n" + "=" * 96)
print("WHAT A KILL LINE *CAN* DO: detect a BAD outcome, which needs far less data")
print("=" * 96)
print("{:<22}{:>10}".format("candidate", "sd bp") + "".join(
    "{:>16}".format("kill@n=" + str(n)) for n in (30, 60, 100)))
for k, v in S.items():
    sd = v.std(ddof=1)
    # one-sided 95%: if true mean were 0, mean would fall below this only 5% of the time
    print("{:<22}{:>10.1f}".format(k, sd) + "".join(
        "{:>+15.1f}bp".format(-za * sd / np.sqrt(n)) for n in (30, 60, 100)))
print("\n   read: at n=60 the rule's running mean dropping below the figure above is 95%-evidence")
print("   that the true edge is NEGATIVE. That is a defensible kill line. Confirming a SMALL")
print("   POSITIVE edge is the thing that needs thousands of trades.")

print("\nSharpe cross-check (Lo 2002): years to establish Sharpe S at 95% ~ (1.96/S)^2")
for k, v in S.items():
    yrs = (te.sum() * 0) or ((t[te][-1] - t[te][0]) / np.timedelta64(365, "D"))
    sh = v.mean() / v.std(ddof=1) * np.sqrt(len(v) / yrs)
    print("   {:<19} annualised Sharpe {:+.2f}  ->  {:.1f} years".format(k, sh, (1.96 / sh) ** 2 if sh > 0 else np.inf))
