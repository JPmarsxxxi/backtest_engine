# === #046 Cell 2 — Feature set C + THE LINEAR BASELINE (ML-lens Forbidden rule #1) ===
# "No model before the LINEAR BENCHMARK is measured on OUR data... you cannot claim complexity paid
# if you never priced simplicity."  (lenses/machine_learning.md)
#
# FEATURE SET C (user call, 2026-09-01): drop tt_pos_ls, tt_acct_ls, retail_v_tt, taker_ls. Binance's
# public archive ships those columns BLANK for ~2022 (verified at source: the daily files are all
# 288 rows, the columns inside are empty). Requiring them deletes 87% of the only bear market in the
# window - and 2022 carries a 31.9% short-label rate vs 26.9% elsewhere. 4 features bought back a year.
# The 23-feature set is NOT abandoned: Cell 4 refits it NaN-native with an is_missing indicator.
#
# TWO baselines, both linear, both pre-registered as ONE rung of the complexity ramp:
#   (a) RIDGE -> forward 12h return.  Gives the literal OOS R^2 that GKX report (their OLS-3 = 0.16%).
#   (b) LOGISTIC -> the 3-class triple-barrier label. The actual task.
# Evaluated on VALIDATION only. The test split is not touched until the end (GKX 2.1).
import sys, os, time
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
from cellplot import cellplot, PAL, GRAY, setup
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix
setup()

DROP = ["tt_pos_ls", "tt_acct_ls", "retail_v_tt", "taker_ls"]
HOLD, EMBARGO = 144, 288
COMM_RT, SPREAD_RT = 6.50, 0.15        # bp round trip: FTMO 0.0325%/side; $1 spread at BTC prices
SWAP_NIGHT, FRI_MULT = 30.0 / 365 * 100, 3.0

Xa = pd.read_parquet("features.parquet")
px = pd.read_parquet("prices.parquet")
z = np.load("dataset.npz", allow_pickle=True)
lab, tend = z["lab"], z["tend"]
cols = [c for c in Xa.columns if c not in DROP]
X = Xa[cols]
n = len(X)
ar = np.arange(n)
print("feature set C: {} features (dropped {})".format(len(cols), ", ".join(DROP)))

# ---- recompute validity / uniqueness / splits for THIS feature set ------------------------------
valid = X.notna().all(axis=1).values & (ar + HOLD < n)
conc = np.zeros(n + 2)
vi = np.where(valid)[0]
np.add.at(conc, vi + 1, 1)
np.add.at(conc, tend[vi] + 1, -1)
conc = np.cumsum(conc)[:n]
inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1e-9), 0.0)
cs = np.r_[0.0, np.cumsum(inv)]
uniq = (cs[np.minimum(tend + 1, n)] - cs[ar + 1]) / np.maximum(tend - ar, 1)

t = px.t.values
B1, B2 = np.datetime64("2023-03-01"), np.datetime64("2024-01-01")
raw = np.select([t < B1, t < B2], [0, 1], default=2)
keep = valid.copy()
for b in (B1, B2):
    keep &= ~((t < b) & (t[tend] >= b))                       # purge
    s = int(np.searchsorted(t, b))
    keep[s:s + EMBARGO] = False                               # embargo
split = np.where(keep, raw, -1)
for s, nm in ((0, "train"), (1, "val"), (2, "test")):
    m = split == s
    print("  {:<6} {:>8,} rows  N_eff {:>6,.0f}   2022 rows {:>7,}".format(
        nm, int(m.sum()), m.sum() * uniq[m].mean(),
        int((m & (pd.DatetimeIndex(t).year == 2022)).sum())))

tr, va = split == 0, split == 1
lcp = np.log(px.c.values)
fwd = lcp[tend] - lcp                                          # realised return to the barrier touch
sc = StandardScaler().fit(X.values[tr])                        # fit on TRAIN only
Xtr, Xva = sc.transform(X.values[tr]), sc.transform(X.values[va])
wtr = uniq[tr]                                                 # AFML ch4 uniqueness weights

# ---- (a) RIDGE -> forward return. The GKX-comparable OOS R^2 -----------------------------------
print("\n" + "=" * 92)
print("(a) RIDGE -> forward return to barrier.  R2_oos = 1 - SSE/SST, SST about the TRAIN mean")
print("=" * 92)
ytr, yva = fwd[tr], fwd[va]
base = np.average(ytr, weights=wtr)                            # the honest null: no information
print("{:>10}{:>14}{:>14}{:>14}".format("alpha", "R2_oos %", "IC (corr)", "train R2 %"))
best = None
for a_ in (1.0, 10.0, 100.0, 1000.0):
    r = Ridge(alpha=a_).fit(Xtr, ytr, sample_weight=wtr)
    pv, pt = r.predict(Xva), r.predict(Xtr)
    r2 = 1 - ((yva - pv) ** 2).sum() / ((yva - base) ** 2).sum()
    r2t = 1 - ((ytr - pt) ** 2).sum() / ((ytr - base) ** 2).sum()
    ic = np.corrcoef(pv, yva)[0, 1]
    print("{:>10.0f}{:>14.4f}{:>14.4f}{:>14.4f}".format(a_, r2 * 100, ic, r2t * 100))
    if best is None or r2 > best[1]:
        best = (a_, r2, pv, ic)
print("\n  GKX benchmark for scale: OLS-3 on US equities = +0.16% monthly R2_oos; their ML best 0.40%.")
print("  NOTE their setting is 30,000 stocks x 900 predictors; ours is 1 asset x {} features.".format(len(cols)))

# ---- (b) LOGISTIC -> the 3-class label ----------------------------------------------------------
print("\n" + "=" * 92)
print("(b) MULTINOMIAL LOGISTIC -> triple-barrier class {short, flat, long}")
print("=" * 92)
Ltr, Lva = lab[tr], lab[va]
prior = np.array([(Ltr == c).mean() for c in (-1, 0, 1)])
ll_null = log_loss(Lva, np.tile(prior, (len(Lva), 1)), labels=[-1, 0, 1])
maj = pd.Series(Ltr).value_counts().idxmax()
print("  base rates (train): short {:.1f}%  flat {:.1f}%  long {:.1f}%".format(*(prior * 100)))
print("  null log-loss on val (predict the train base rates) = {:.5f}".format(ll_null))
print("  majority-class accuracy on val = {:.4f}\n".format((Lva == maj).mean()))
print("{:>10}{:>13}{:>13}{:>16}{:>12}".format("C", "log-loss", "McFadden R2", "accuracy", "vs major"))
bestl = None
for c_ in (0.001, 0.01, 0.1, 1.0):
    m_ = LogisticRegression(C=c_, max_iter=2000, solver="lbfgs")
    m_.fit(Xtr, Ltr, sample_weight=wtr)
    pp = m_.predict_proba(Xva)
    ll = log_loss(Lva, pp, labels=list(m_.classes_))
    acc = accuracy_score(Lva, m_.predict(Xva))
    print("{:>10.3f}{:>13.5f}{:>13.4f}{:>16.4f}{:>+12.4f}".format(
        c_, ll, 1 - ll / ll_null, acc, acc - (Lva == maj).mean()))
    if bestl is None or ll < bestl[1]:
        bestl = (c_, ll, m_, pp)

# ---- (c) does it survive COST? the only question that matters -----------------------------------
print("\n" + "=" * 92)
print("(c) ECONOMIC READOUT - best logistic, non-overlapping trades, FTMO costs")
print("=" * 92)
c_, _, mdl, pp = bestl
cls = list(mdl.classes_)
side_all = np.array(cls)[pp.argmax(1)]
conf = pp.max(1)
vidx = np.where(va)[0]
roll_h = np.array([22 if ((x.month, x.day) >= (12, 8) or (x.month, x.day) <= (3, 8)) else 21
                   for x in pd.DatetimeIndex(t)])
hr = pd.DatetimeIndex(t).hour.values
is_roll = np.r_[False, (hr[1:] == roll_h[1:]) & (hr[:-1] != roll_h[1:])]
is_fri = pd.DatetimeIndex(t).dayofweek.values == 4
cum_r = np.cumsum(is_roll * np.where(is_fri, FRI_MULT, 1.0))
print("{:>12}{:>9}{:>12}{:>11}{:>11}{:>10}".format("min conf", "trades", "gross bp", "cost bp", "net bp", "Sharpe"))
for thr in (0.0, 0.40, 0.50, 0.60):
    busy, rows = -1, []
    for i, gi in enumerate(vidx):
        if side_all[i] == 0 or conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        g = (lcp[e] - lcp[gi]) * 1e4 * side_all[i]
        cst = COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])
        rows.append(g - cst)
        busy = e
    if len(rows) < 5:
        print("{:>12.2f}{:>9}   -- too few trades --".format(thr, len(rows)))
        continue
    nb = np.array(rows)
    yrs = (t[va][-1] - t[va][0]) / np.timedelta64(365, "D")
    print("{:>12.2f}{:>9}{:>12.2f}{:>11.2f}{:>+11.2f}{:>10.2f}".format(
        thr, len(nb), nb.mean() + COMM_RT + SPREAD_RT, COMM_RT + SPREAD_RT, nb.mean(),
        nb.mean() / nb.std() * np.sqrt(len(nb) / yrs)))

np.savez_compressed("dataset_C.npz", split=split, uniq=uniq, valid=valid,
                    cols=np.array(cols, dtype=object))
print("\nbanked: dataset_C.npz")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
a.scatter(best[2], yva * 1e4, s=1, alpha=.06, color=PAL[0])
a.axhline(0, color=GRAY, lw=.8)
a.axvline(0, color=GRAY, lw=.8)
a.set_xlabel("ridge prediction")
a.set_ylabel("realised return, bp")
a.set_title("(a) ridge: R2_oos {:+.4f}%  IC {:+.3f}".format(best[1] * 100, best[3]))
a = ax[1]
cm = confusion_matrix(Lva, mdl.predict(Xva), labels=[-1, 0, 1], normalize="true")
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
a.set_title("(b) logistic, row-normalised")
a = ax[2]
co = pd.Series(mdl.coef_[cls.index(1)] - mdl.coef_[cls.index(-1)], index=cols).sort_values()
a.barh(np.arange(len(co)), co.values, color=[PAL[3] if v < 0 else PAL[0] for v in co.values])
a.set_yticks(np.arange(len(co)))
a.set_yticklabels(co.index, fontsize=7)
a.axvline(0, color=GRAY, lw=.8)
a.set_title("long-minus-short coefficient")
cellplot(fig, 2, "linear_baseline")
