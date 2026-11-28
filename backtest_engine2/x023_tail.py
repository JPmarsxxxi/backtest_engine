"""x023_tail — how fat is the LEFT TAIL of the overnight book, and would a stop have helped?

Question this answers (user, 2026-08-13): live #023 takes occasional big losing nights (-96bp,
-116bp in the first 17). Is that a real fat left tail, or 9-night bad luck? And does the tail
justify building a v3 with a stop / vol-scaled sizing?

Method (nothing new — reuses the pipeline that graduated #023-v2 so the answer is comparable):
  * data      = overnight_rf_features.yahoo_ohlc (SPY real prints + VIX), same hygiene as live
  * nights    = on_bp = open(T+1)/close(T)-1 in bp, valid mask = the notebook's (drops stale opens)
  * cohorts   = ALL nights | v1-traded (close > 200d SMA) | v2-traded (RF p >= 0.52, WALK-FORWARD
                so the traded flag is out-of-sample: expanding window, refit each Jan, recipe
                frozen d8/l50/none/seed16 — identical to retrain_overnight_rf.py)
  * measures  = moments, empirical VaR/CVaR, left-vs-right tail asymmetry, P&L concentration,
                era stability, and the FTMO framing (worst night at the leverage +10%/yr needs)

Deliberately NOT answered here: whether a STOP would have caught the tail. That is path-dependent
and close-to-open data has no path. This script sizes the problem; the stop test needs M1/tick.
"""
import sys
import numpy as np
import pandas as pd
import overnight_rf_features as orf

THR = 0.52
FEATS = None  # taken from the live artifact so research == live


def load():
    px = orf.yahoo_ohlc("SPY")
    vix = orf.yahoo_ohlc("%5EVIX")["close"]
    F, on_bp, valid = orf.build_features(px, vix)
    ds = F[valid & F.notna().all(axis=1)]
    on = on_bp[ds.index]
    print(f"nights: {len(ds):,}  {ds.index.min().date()} -> {ds.index.max().date()}  "
          f"base rate P(green)={float((on > 0).mean()):.3f}")
    return ds, on


def walk_forward_traded(ds, on, feats, start_year=2015):
    """OOS traded-flag per night: expanding window, refit each January, frozen recipe."""
    from sklearn.ensemble import RandomForestClassifier
    y = (on > 0).astype(int)
    flag = pd.Series(False, index=ds.index)
    prob = pd.Series(np.nan, index=ds.index)
    for yr in range(start_year, ds.index.year.max() + 1):
        tr = ds.index < f"{yr}-01-01"
        te = (ds.index >= f"{yr}-01-01") & (ds.index < f"{yr + 1}-01-01")
        if te.sum() == 0 or tr.sum() < 500:
            continue
        m = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=50,
                                   class_weight=None, random_state=16, n_jobs=-1)
        m.fit(ds.loc[tr, feats], y[tr])
        p = m.predict_proba(ds.loc[te, feats])[:, 1]
        prob[te] = p
        flag[te] = p >= THR
        print(f"   {yr}: train {tr.sum():,} -> test {te.sum():3d} nights, traded {(p >= THR).mean():.0%}")
    return flag, prob


def tail_report(name, r):
    """r = night returns in bp for the cohort (only nights the book is actually IN the market)."""
    r = r.dropna()
    n = len(r)
    if n < 30:
        print(f"\n{name}: n={n} — too few to report")
        return
    q = lambda p: float(np.percentile(r, p))
    left, right = r[r <= q(5)], r[r >= q(95)]
    tot = r.sum()
    worst5 = r.nsmallest(int(np.ceil(n * 0.05))).sum()
    best5 = r.nlargest(int(np.ceil(n * 0.05))).sum()
    print(f"\n=== {name}  (n={n:,} nights, {r.index.min().date()} -> {r.index.max().date()})")
    print(f"  mean {r.mean():+.2f} bp   std {r.std():.1f}   skew {r.skew():+.2f}   "
          f"excess kurt {r.kurt():+.1f}")
    print(f"  VaR95 {q(5):+.0f}   VaR99 {q(1):+.0f}   CVaR95 {left.mean():+.0f}   "
          f"CVaR99 {r[r <= q(1)].mean():+.0f}  (bp)")
    print(f"  P(night < -100bp) {float((r < -100).mean()):.2%}   "
          f"P(night > +100bp) {float((r > 100).mean()):.2%}   "
          f"-> left/right ratio {float((r < -100).mean()) / max(float((r > 100).mean()), 1e-9):.2f}x")
    print(f"  P(night < -200bp) {float((r < -200).mean()):.2%}   "
          f"P(night > +200bp) {float((r > 200).mean()):.2%}")
    print(f"  tail symmetry: |CVaR95 left| {abs(left.mean()):.0f} vs CVaR95 right {right.mean():.0f} "
          f"-> {'LEFT fatter' if abs(left.mean()) > right.mean() else 'RIGHT fatter'} "
          f"by {abs(left.mean()) / max(right.mean(), 1e-9):.2f}x")
    print(f"  worst 5% of nights cost {worst5:+,.0f} bp; best 5% earn {best5:+,.0f} bp; "
          f"all-in total {tot:+,.0f} bp")
    print(f"  worst 10 nights: " + ", ".join(f"{d.date()} {v:+.0f}" for d, v in r.nsmallest(10).items()))
    print("  by era:")
    for era, g in r.groupby(pd.cut(r.index.year, [1990, 2000, 2008, 2015, 2020, 2030],
                                   labels=["<2000", "00-07", "08-14", "15-19", "20+"]),
                            observed=True):
        if len(g) > 30:
            print(f"    {era}: n={len(g):>5,}  mean {g.mean():+6.2f}  std {g.std():6.1f}  "
                  f"P(<-100bp) {float((g < -100).mean()):.2%}  worst {g.min():+.0f}")
    return r


def ftmo_frame(r, label):
    """At the leverage needed for +10%/yr, what does the worst night become vs the 5% daily limit?"""
    r = r.dropna()
    ann = r.mean() * 252 / 1e4               # unlevered fractional return per year
    if ann <= 0:
        print(f"\nFTMO frame [{label}]: unlevered edge {ann:.2%}/yr <= 0 — leverage undefined.")
        return
    lev = 0.10 / ann
    print(f"\nFTMO frame [{label}]: unlevered {ann:.2%}/yr -> need {lev:.1f}x to reach +10%/yr")
    print(f"  worst historical night {r.min():+.0f} bp -> {r.min() / 1e4 * lev:+.2%} day at that size")
    print(f"  VaR99 night {np.percentile(r, 1):+.0f} bp -> {np.percentile(r, 1) / 1e4 * lev:+.2%} day")
    print(f"  nights that would BREACH the 5% daily loss limit: "
          f"{float((r / 1e4 * lev < -0.05).mean()):.2%} of nights "
          f"({int((r / 1e4 * lev < -0.05).sum())} in sample)")
    print(f"  nights breaching a 2.5% soft budget: {float((r / 1e4 * lev < -0.025).mean()):.2%}")


if __name__ == "__main__":
    import joblib
    art = joblib.load("data/overnight_rf_v2.joblib")
    FEATS = art["feats"]
    ds, on = load()

    tail_report("ALL nights (buy-and-hold overnight)", on)

    v1 = on[ds["in_mkt"] == 1]
    tail_report("v1 cohort — nights close > 200d SMA", v1)

    if "--fast" not in sys.argv:
        print("\nwalk-forward RF traded flags (OOS, annual refit):")
        flag, prob = walk_forward_traded(ds, on, FEATS)
        v2 = on[flag]
        tail_report("v2 cohort — RF p>=0.52, WALK-FORWARD OOS", v2)
        skipped = on[(~flag) & prob.notna()]
        tail_report("v2 SKIPPED nights (what the model declined)", skipped)
        ftmo_frame(v2, "v2 walk-forward")
        pd.DataFrame({"on_bp": on, "prob": prob, "traded": flag}).to_parquet("data/x023_tail_nights.parquet")
        print("\nbanked -> data/x023_tail_nights.parquet")

    ftmo_frame(v1, "v1 200d filter")
