# Full P&L for every candidate, on the same footing: 1x notional per trade, flat between trades.
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

tr9, va9, te9 = split9 == 0, split9 == 1, split9 == 2
act = tr9 & (lab9 != 0)
w = uniq9[act] / uniq9[act].mean()
rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                            max_samples=min(float(uniq9[act].mean()) * 3, .99),
                            random_state=7, n_jobs=-1).fit(Xc.values[act], (lab9[act] == 1).astype(int),
                                                           sample_weight=w)
p_va = rf.predict_proba(Xc.values[va9])[:, 1]
THR = float(np.quantile(np.maximum(p_va, 1 - p_va), 0.75))
p_te = rf.predict_proba(Xc.values[te9])[:, 1]

fz, ad = X.funding_z.values, X.adv.values


def pnl(name, msk, side_full, take_full, cap=10000.0):
    idx = np.where(msk)[0]
    busy, rows = -1, []
    for i, gi in enumerate(idx):
        if not take_full[i] or gi <= busy:
            continue
        e = tend9[gi]
        gr = (lcp[e] - lcp[gi]) * 1e4 * side_full[i]
        rows.append((t[msk][i], gr - cost9[gi]))
        busy = e
    if len(rows) < 3:
        return None
    ts = [r[0] for r in rows]
    nb = np.array([r[1] for r in rows])
    eq = cap * np.cumprod(1 + nb / 1e4)
    yrs = (t[msk][-1] - t[msk][0]) / np.timedelta64(365, "D")
    dd = (eq / np.maximum.accumulate(np.r_[cap, eq])[1:] - 1).min()
    tot = eq[-1] / cap - 1
    return dict(name=name, n=len(nb), bp=nb.mean(), total=tot * 100,
                ann=((1 + tot) ** (1 / yrs) - 1) * 100, pnl=eq[-1] - cap,
                sh=nb.mean() / nb.std() * np.sqrt(len(nb) / yrs), dd=dd * 100, yrs=yrs)


side_te = np.where(p_te >= .5, 1, -1)
conf_te = np.maximum(p_te, 1 - p_te)
side_va = np.where(p_va >= .5, 1, -1)
conf_va = np.maximum(p_va, 1 - p_va)
R = [pnl("NEW model, top-25%  VAL", va9, side_va, conf_va >= THR),
     pnl("NEW model, top-25%  TEST", te9, side_te, conf_te >= THR),
     pnl("NEW model, all trades TEST", te9, side_te, np.ones(te9.sum(), bool)),
     pnl("#045 rule            TEST", te9, np.ones(te9.sum(), int), ((fz < -1.5) & (ad > 1.0))[te9])]

print("=" * 112)
print("P&L - $10,000 account, 1x notional per trade, flat between trades, all costs charged")
print("=" * 112)
print("{:<30}{:>7}{:>9}{:>10}{:>11}{:>11}{:>9}{:>9}".format(
    "candidate", "trades", "bp/trade", "total %", "ann %", "$ P&L", "Sharpe", "maxDD %"))
for r in R:
    if r is None:
        continue
    print("{:<30}{:>7}{:>+9.2f}{:>+10.2f}{:>+11.2f}{:>+11,.0f}{:>9.2f}{:>9.2f}".format(
        r["name"], r["n"], r["bp"], r["total"], r["ann"], r["pnl"], r["sh"], r["dd"]))
print("\nwindow: {:.2f} years".format(R[1]["yrs"]))
print("\nNOTE these are 1x-notional-per-trade returns. The account is FLAT most of the time, so this")
print("is NOT an account-level Sharpe - #045 measured that gap directly: per-trade 1.00 -> account 0.72.")
print("To hit FTMO's +10% target you would lever ~2-3x, which scales maxDD by the same factor.")
