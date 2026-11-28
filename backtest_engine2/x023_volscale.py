"""x023_volscale — does volatility-scaled sizing get #023-v2 under FTMO's drawdown limit?

WHY (2026-08-13, after the leverage correction): at the 0.95x needed for +10%/yr the v2 book runs
maxDD -16.8% (Mar-2020) and -15.8% (2025) — it BREACHES FTMO's 10% total-loss limit in 2 of 12 years,
while being positive in all 12. Return is not the problem; drawdown is. A stop (Kaminski-Lo) and a
predictive veto (killed by the mirror test, x023_riskmodel_shap.py) both fail. The route the literature
actually supports is scaling by PREDICTABLE VARIANCE — Barroso & Santa-Clara (2015) lifted momentum
Sh 0.53 -> 0.97 and removed the crash tail this way; Daniel & Moskowitz (2016) extended it.
Counterweight: Cederburg et al. (JFE 2020) — vol-managed portfolios often fail OOS on structural
instability. So we test it, we don't assume it.

PRE-COMMITTED (declared before running — TWO counted trials, no others):
  A (primary, Barroso-faithful): sigma_hat = trailing 60-night std of overnight returns (all nights,
     entry-knowable, no cohort dependency).
  B (secondary): sigma_hat = walk-forward RF REGRESSION forecast of |on_bp| using the same 39 features
     as the risk model (30 alpha + 9 crash-risk). Frozen recipe, expanding window, annual refit.
  Sizing: w_t = clip(target/sigma_hat_t, 0, CAP), CAP = 2x baseline exposure, target set so mean(w)=1.
  Comparison: EVERY book rescaled to exactly +10%/yr, then compare maxDD. That is the decision-relevant
  question ("at FTMO's required return, what drawdown do I run?"), and it neutralises the sizing constant.
  PASS if maxDD at +10%/yr drops below 10% (clears the FTMO total-loss limit) without cutting Sharpe.
  KILL if maxDD stays >=10%, or Sharpe falls materially.

HONESTY NOTE: normalising to +10%/yr uses full-sample mean = in-sample for BOTH books equally. This is a
comparison of drawdown SHAPE at matched return, not a live-tradable claim. An expanding-window version of
the target is reported alongside as the OOS-honest check.
"""
import numpy as np
import pandas as pd

CAP_MULT = 2.0
VOL_WIN = 60


def stats(r_frac, label):
    """r_frac = per-night fractional returns of the SIZED book (already levered)."""
    eq = (1 + r_frac).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = (r_frac.index.max() - r_frac.index.min()).days / 365.25
    ann = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r_frac.std() * np.sqrt(len(r_frac) / yrs)
    sh = ann / vol if vol else np.nan
    worst_yr_dd = dd.groupby(dd.index.year).min()
    return {
        "label": label, "ann%": ann * 100, "vol%": vol * 100, "Sharpe": sh,
        "maxDD%": dd.min() * 100, "worst_night%": r_frac.min() * 100,
        "n_daily_breach": int((r_frac < -0.05).sum()),
        "n_yrs_DD_over_10": int((worst_yr_dd < -0.10).sum()),
        "yrs": len(worst_yr_dd),
    }


def to_target(r_bp, w, target_ann=0.10):
    """Scale a weight series so the book returns exactly target_ann per year, then return net returns."""
    base = (r_bp / 1e4) * w
    yrs = (r_bp.index.max() - r_bp.index.min()).days / 365.25
    lev = target_ann / (base.mean() * len(base) / yrs)
    return base * lev, lev


if __name__ == "__main__":
    import joblib
    import overnight_rf_features as orf
    import x023_riskmodel as rm
    from sklearn.ensemble import RandomForestRegressor

    art = joblib.load("data/overnight_rf_v2.joblib")
    px = orf.yahoo_ohlc("SPY")
    vix = orf.yahoo_ohlc("%5EVIX")["close"]
    F, on_bp, valid = orf.build_features(px, vix)
    ds = F[valid & F.notna().all(axis=1)]
    on_all = on_bp[ds.index]

    tail = pd.read_parquet("data/x023_tail_nights.parquet")
    traded = tail["traded"].reindex(ds.index).fillna(False).astype(bool)

    # ---- Trial A: trailing realised vol (shift(1) = strictly entry-knowable) ----
    sig_a = on_all.rolling(VOL_WIN).std().shift(1)

    # ---- Trial B: walk-forward RF forecast of |on_bp| ----
    N = rm.new_information(ds.index)
    X = pd.concat([ds[art["feats"]], N], axis=1).dropna()
    yabs = on_all.reindex(X.index).abs()
    sig_b = pd.Series(np.nan, index=X.index)
    print("Trial B — walk-forward vol regression:")
    for yr in range(2015, X.index.year.max() + 1):
        tr = X.index < f"{yr}-01-01"
        te = (X.index >= f"{yr}-01-01") & (X.index < f"{yr + 1}-01-01")
        if te.sum() == 0 or tr.sum() < 500:
            continue
        m = RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=50,
                                  random_state=16, n_jobs=-1).fit(X[tr], yabs[tr])
        sig_b[te] = m.predict(X[te])
        print(f"   {yr}: train {tr.sum():,} -> test {te.sum():3d}")

    # ---- assemble on the traded cohort, 2015+ (walk-forward availability) ----
    idx = on_all.index[traded & (on_all.index >= "2015-01-01")]
    r = on_all.reindex(idx)
    A = sig_a.reindex(idx)
    B = sig_b.reindex(idx)
    keep = r.notna() & A.notna() & B.notna()
    r, A, B = r[keep], A[keep], B[keep]
    print(f"\ncohort: {len(r):,} traded nights {r.index.min().date()} -> {r.index.max().date()}")
    print(f"vol forecast corr(A_realised, B_model) = {A.corr(B):.3f}")
    print(f"  corr(A, |r|) = {A.corr(r.abs()):.3f}   corr(B, |r|) = {B.corr(r.abs()):.3f}  "
          f"<- which forecasts tonight's move better")

    books = {"baseline (flat size)": pd.Series(1.0, index=r.index)}
    for nm, s in (("A: 1/realised-vol", A), ("B: 1/model-vol", B)):
        w = 1.0 / s
        w = w / w.mean()                       # mean exposure 1.0
        books[nm] = w.clip(upper=CAP_MULT)

    rows = []
    for nm, w in books.items():
        rr, lev = to_target(r, w)
        st = stats(rr, nm)
        st["lev@10%"] = lev
        rows.append(st)
    out = pd.DataFrame(rows).set_index("label")
    print("\n=== ALL BOOKS RESCALED TO +10%/yr — compare drawdown ===")
    print(out[["ann%", "vol%", "Sharpe", "maxDD%", "worst_night%",
               "n_daily_breach", "n_yrs_DD_over_10", "lev@10%"]].round(2).to_string())

    base_dd = out.loc["baseline (flat size)", "maxDD%"]
    base_sh = out.loc["baseline (flat size)", "Sharpe"]
    print("\n=== VERDICT (pre-committed: PASS iff maxDD > -10% and Sharpe not materially cut) ===")
    for nm in ("A: 1/realised-vol", "B: 1/model-vol"):
        dd, sh = out.loc[nm, "maxDD%"], out.loc[nm, "Sharpe"]
        verdict = "PASS" if (dd > -10 and sh >= base_sh - 0.05) else "KILL"
        print(f"  {nm:<20} maxDD {dd:+6.2f}% (base {base_dd:+.2f}%)  "
              f"Sharpe {sh:.2f} (base {base_sh:.2f})  -> {verdict}")

    print("\n  drawdown by year at +10%/yr (the FTMO -10% line):")
    per = {}
    for nm, w in books.items():
        rr, _ = to_target(r, w)
        eq = (1 + rr).cumprod()
        per[nm] = (eq / eq.cummax() - 1).groupby(lambda d: d.year).min() * 100
    print(pd.DataFrame(per).round(1).to_string())

    print("\n  OOS-honest check (expanding-window target, no full-sample constant):")
    for nm, w in books.items():
        base = (r / 1e4) * w
        exp_mean = base.expanding(250).mean().shift(1)
        lev_t = (0.10 / (exp_mean * 179)).clip(0, 5)
        rr = (base * lev_t).dropna()
        eq = (1 + rr).cumprod()
        yrs = (rr.index.max() - rr.index.min()).days / 365.25
        print(f"    {nm:<20} ann {(eq.iloc[-1] ** (1 / yrs) - 1) * 100:+6.2f}%   "
              f"maxDD {(eq / eq.cummax() - 1).min() * 100:+6.2f}%")
