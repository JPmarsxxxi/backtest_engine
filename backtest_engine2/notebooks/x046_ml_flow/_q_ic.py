# IC and Sharpe for the cross-asset run. IC was never computed - AUC is rank-accuracy on the binary
# label; IC is the correlation between the model's signal and the actual forward return, which is the
# number the rest of this repo quotes (#027 IC +0.0205, #036 carry IC +0.087).
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

print("{:<6}{:>9}{:>11}{:>11}{:>9}{:>11}{:>11}".format(
    "coin", "AUC", "IC(pearson)", "IC(spearman)", "N_eff", "t on IC", "sig?"))
STORE = {}
for tag in ("BTC", "ETH", "SOL"):
    o = OUT[tag]
    tr, va = o["sp"] == 0, o["sp"] == 1
    act = tr & (o["y"] != 0)
    w = o["uq"][act] / o["uq"][act].mean()
    rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                                max_samples=min(float(o["uq"][act].mean()) * 3, .99),
                                random_state=7, n_jobs=-1)
    rf.fit(o["F"].values[act], (o["y"][act] == 1).astype(int), sample_weight=w)
    p = rf.predict_proba(o["F"].values[va])[:, 1]
    sig = p - 0.5                                    # signed signal
    net_fwd = o["g"][va] - o["cost"][va]             # net return to a LONG opened at that bar, bp
    m = np.isfinite(sig) & np.isfinite(net_fwd)
    ic_p = np.corrcoef(sig[m], net_fwd[m])[0, 1]
    ic_s = stats.spearmanr(sig[m], net_fwd[m]).statistic
    neff = va.sum() * o["uq"][va].mean()
    t_ic = ic_p * np.sqrt(max(neff - 2, 1)) / np.sqrt(max(1 - ic_p ** 2, 1e-12))
    av = (o["y"] != 0)[va]
    auc = roc_auc_score((o["y"][va][av] == 1).astype(int), p[av])
    print("{:<6}{:>9.4f}{:>11.4f}{:>11.4f}{:>9,.0f}{:>11.2f}{:>11}".format(
        tag, auc, ic_p, ic_s, neff, t_ic, "yes" if abs(t_ic) > 1.96 else "no"))
    STORE[tag] = (p, o, va)

print("\nfor scale, ICs already in this repo:  #027 intraday PCA residual +0.0205 (~30 sigma)")
print("                                      #036 FX carry, total-return  +0.087 (t 1.65)")

print("\n" + "=" * 92)
print("SHARPE by confidence cut (annualised, net of costs) - validation")
print("=" * 92)
print("{:<6}".format("coin") + "".join("{:>16}".format(c) for c in
      ("all trades", "top 50%", "top 25%", "top 10%")))
for tag in ("BTC", "ETH", "SOL"):
    p, o, va = STORE[tag]
    side = np.where(p >= .5, 1, -1)
    conf = np.maximum(p, 1 - p)
    vidx = np.where(va)[0]
    cells = []
    for q in (0.0, .50, .75, .90):
        thr = 0.0 if q == 0 else float(np.quantile(conf, q))
        busy, nn = -1, []
        for i, gi in enumerate(vidx):
            if conf[i] < thr or gi <= busy:
                continue
            e = o["te"][gi]
            nn.append((np.log(RAW[tag].c.values[e]) - np.log(RAW[tag].c.values[gi])) * 1e4 * side[i] - o["cost"][gi])
            busy = e
        nn = np.array(nn)
        yrs = (o["idx"][va][-1] - o["idx"][va][0]).days / 365.25
        cells.append("{:+.2f} (n={})".format(nn.mean() / nn.std() * np.sqrt(len(nn) / yrs), len(nn))
                     if len(nn) > 10 else "--")
    print("{:<6}".format(tag) + "".join("{:>16}".format(c) for c in cells))
print("\nreminder: these Sharpes are per-TRADE-series annualised by trade frequency, and the account")
print("is flat most of the time. Account-level Sharpe is lower (the #045 lesson: 1.00 -> 0.72).")
