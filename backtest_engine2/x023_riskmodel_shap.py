"""x023_riskmodel_shap — SHAP read-out of the tail model, plus the MIRROR test.

Two questions:
  1. What is the risk model actually keying on? (SHAP, same tool the alpha notebook used —
     impurity importance is biased toward continuous features and all 9 new ones are continuous.)
  2. THE MIRROR TEST — the decisive one. Fit the identical model on the OPPOSITE target
     (night >= +100bp). If "predict a crash" and "predict a melt-up" are the same model, then the
     thing being predicted is MAGNITUDE, and no veto built on it can ever be directional.
     Measured as: correlation of the two OOS probability series + agreement of their SHAP rankings.
"""
import numpy as np
import pandas as pd
import joblib
import overnight_rf_features as orf
import x023_riskmodel as rm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

TRAIN_END = "2015-01-01"


def fit(X, y, tr):
    return RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=50,
                                  class_weight=None, random_state=16, n_jobs=-1).fit(X[tr], y[tr])


if __name__ == "__main__":
    import shap

    art = joblib.load("data/overnight_rf_v2.joblib")
    px = orf.yahoo_ohlc("SPY")
    vix = orf.yahoo_ohlc("%5EVIX")["close"]
    F, on_bp, valid = orf.build_features(px, vix)
    ds = F[valid & F.notna().all(axis=1)]
    on = on_bp[ds.index]
    N = rm.new_information(ds.index)
    NEW = list(N.columns)
    X = pd.concat([ds[art["feats"]], N], axis=1).dropna()
    r = on.reindex(X.index)
    tr = X.index < TRAIN_END
    te = ~tr

    y_bad = (r <= -100).astype(int)
    y_good = (r >= 100).astype(int)
    m_bad, m_good = fit(X, y_bad, tr), fit(X, y_good, tr)
    p_bad = pd.Series(m_bad.predict_proba(X[te])[:, 1], index=X.index[te])
    p_good = pd.Series(m_good.predict_proba(X[te])[:, 1], index=X.index[te])

    print(f"OOS 2015+ ({te.sum():,} nights)")
    print(f"  AUC  P(night <= -100bp) = {roc_auc_score(y_bad[te], p_bad):.3f}")
    print(f"  AUC  P(night >= +100bp) = {roc_auc_score(y_good[te], p_good):.3f}")

    print("\n=== SHAP (mean |SHAP|, sampled OOS rows) ===")
    samp = X[te].sample(min(1500, int(te.sum())), random_state=16)
    out = {}
    for name, m in (("CRASH model", m_bad), ("MELT-UP model", m_good)):
        sv = shap.TreeExplainer(m).shap_values(samp)
        sv = sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv
        s = pd.Series(np.abs(sv).mean(0), index=samp.columns).sort_values(ascending=False)
        out[name] = s
        print(f"\n  {name} — top 10:")
        for k, v in s.head(10).items():
            print(f"    {k:<16} {v:.5f}   {'<-- NEW' if k in NEW else ''}")
        print(f"    NEW-9 share of total |SHAP|: {s[NEW].sum() / s.sum():.1%}")

    a, b = out["CRASH model"], out["MELT-UP model"]
    print("\n=== THE MIRROR TEST ===")
    print(f"  corr(p_crash, p_meltup) across {len(p_bad):,} OOS nights = {p_bad.corr(p_good):.3f}")
    print(f"  Spearman corr of the two SHAP rankings                  = "
          f"{a.rank().corr(b.rank(), method='spearman'):.3f}")
    print(f"  top-10 feature overlap: {len(set(a.head(10).index) & set(b.head(10).index))}/10")
    print("\n  interpretation: corr -> 1 means the crash model and the melt-up model are the SAME "
          "model.\n  Whatever it predicts, it is not direction.")

    # what a decile of p_crash actually contains
    print("\n=== what p_crash deciles actually hold (OOS) ===")
    d = pd.qcut(p_bad, 10, labels=False, duplicates="drop")
    g = pd.DataFrame({"r": r[te], "d": d}).groupby("d")["r"]
    print("  decile  mean_r   mean|r|   P(<=-100)  P(>=+100)")
    for k, v in g:
        print(f"    {int(k)+1:>2}   {v.mean():+7.2f}  {v.abs().mean():7.1f}    "
              f"{v.le(-100).mean():6.1%}    {v.ge(100).mean():6.1%}")
