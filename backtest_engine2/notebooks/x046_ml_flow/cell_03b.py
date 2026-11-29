# === #046 Cell 3b — IS THE GAIN DIRECTIONAL, OR IS IT A VOLATILITY FORECAST? ===
# The permutation importance ranks rv_ratio #1 and dow #2, with #045's funding_z at #12 and adv #10.
# That is a warning, not a win. The barriers are set at +/-1 x CURRENT realised vol, so whether a
# barrier is touched at all depends on whether FUTURE vol exceeds CURRENT vol - and vol mean-reverts,
# which rv_ratio measures directly. A model can score well on the 3-class problem purely by calling
# FLAT vs RESOLVED, which is a volatility forecast and pays nothing: you cannot trade "something
# will happen". #041 already established |move| is predictable while direction is not.
# So decompose the task into its two halves and see which one the McFadden R2 came from.
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

rf, pp = best["rf"], best["pp"]
cls = list(rf.classes_)
i_s, i_f, i_l = cls.index(-1), cls.index(0), cls.index(1)
resolved = Lva != 0

# --- half 1: FLAT vs RESOLVED (a volatility question) -------------------------------------------
p_res = pp[:, i_s] + pp[:, i_l]
auc_res = roc_auc_score(resolved.astype(int), p_res)
base_res = resolved.mean()
ll_res_null = log_loss(resolved.astype(int), np.full(len(Lva), base_res))
ll_res = log_loss(resolved.astype(int), np.clip(p_res, 1e-9, 1 - 1e-9))
print("HALF 1 - will a barrier be touched at all?  (a VOLATILITY forecast, pays nothing)")
print("   base rate resolved {:.4f}   AUC {:.4f}   McFadden R2 {:+.4f}".format(
    base_res, auc_res, 1 - ll_res / ll_res_null))

# --- half 2: LONG vs SHORT given resolved (the question that pays) ------------------------------
pl = pp[resolved][:, i_l] / np.clip(pp[resolved][:, i_l] + pp[resolved][:, i_s], 1e-9, None)
yl = (Lva[resolved] == 1).astype(int)
auc_dir = roc_auc_score(yl, pl)
base_dir = yl.mean()
ll_dir_null = log_loss(yl, np.full(len(yl), base_dir))
ll_dir = log_loss(yl, np.clip(pl, 1e-9, 1 - 1e-9))
print("\nHALF 2 - WHICH barrier, given one is touched?  (DIRECTION - the half that pays)")
print("   base rate long {:.4f}   AUC {:.4f}   McFadden R2 {:+.4f}".format(
    base_dir, auc_dir, 1 - ll_dir / ll_dir_null))
print("   AUC 0.50 = coin flip. #041 says direction is unpredictable; this is that test on our data.")

# --- and the readout that decides it: on the trades it actually takes ---------------------------
side = np.array(cls)[pp.argmax(1)]
conf = pp.max(1)
for thr in (0.0, 0.40):
    m = (side != 0) & (conf >= thr)
    if m.sum() < 5:
        continue
    hit = (np.sign(fwd[va][m]) == side[m]).mean()
    print("\n  predicted-side trades @conf>={:.2f}: n={:,}  directional hit rate {:.4f}  "
          "(coin flip 0.50)".format(thr, int(m.sum()), hit))
    print("    of these, {:.1f}% are LONG calls".format((side[m] == 1).mean() * 100))

# --- is rv_ratio simply the flat/resolved detector? ---------------------------------------------
rr = X.rv_ratio.values[va]
q = pd.qcut(rr, 5, labels=False, duplicates="drop")
print("\nrv_ratio quintile -> what actually happens (val):")
print("  {:<8}{:>12}{:>12}{:>12}".format("quintile", "resolved %", "long %", "short %"))
for k in range(int(np.nanmax(q)) + 1):
    m = q == k
    print("  {:<8}{:>11.1f}%{:>11.1f}%{:>11.1f}%".format(
        k + 1, resolved[m].mean() * 100, (Lva[m] == 1).mean() * 100, (Lva[m] == -1).mean() * 100))
print("\n  if 'resolved %' varies strongly across quintiles but long% vs short% does NOT,")
print("  then rv_ratio is a VOLATILITY detector and the model's edge is non-directional.")
