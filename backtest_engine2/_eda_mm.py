"""EDA — MARKET-MAKER lens, deep pass.  (finding-alphas/lenses/market-maker.md)

Not "is there a signal". This lens asks WHERE AND WHEN IS COST LOW RELATIVE TO OPPORTUNITY, because
that ratio is what has killed every idea in the log.

Five questions, in order:
  Q1 WHAT SETS THE SPREAD?         decompose quoted half-spread: hour, weekday, vol state
  Q2 IS THE SPREAD FORECASTABLE?   if tight periods are predictable one step ahead, entries can be
                                   timed into them — attacks the cost wall with NO new signal
  Q3 OPPORTUNITY / COST SURFACE    E|forward move| / round-trip, across instrument x hour x state
  Q4 ADVERSE SELECTION             after the spread widens, does price move AGAINST the taker?
                                   separates inventory widening (transient) from information
  Q5 BID/ASK ASYMMETRY             does one side widen more? an inventory tell invisible in mids

Discovery sample only (--split-end). Nothing here is a claim; every line is a measurement.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
L = []


def say(s=""):
    L.append(s)
    print(s)


def load_fx(p, split_end):
    b = pd.read_parquet(os.path.join(DATA, f"{p}_bid_1m.parquet"))
    a = pd.read_parquet(os.path.join(DATA, f"{p}_ask_1m.parquet"))
    for d in (b, a):
        d["t"] = pd.to_datetime(d.open_time, unit="ms", utc=True, errors="coerce")
    d = pd.concat([b.set_index("t").close.rename("bid"),
                   a.set_index("t").close.rename("ask")], axis=1).dropna()
    d = d[d.ask > d.bid]
    if split_end is not None:
        d = d[d.index <= split_end]
    d["mid"] = (d.bid + d.ask) / 2
    d["half"] = (d.ask - d.bid) / 2 / d.mid * BP
    return d


def load_wti(split_end):
    """WTI was pulled for Arc C as 2,127 per-day files and then barely used. Reassemble it."""
    fs = sorted(glob.glob(os.path.join(DATA, "duka_wti_days", "*.parquet")))
    out = []
    for f in fs:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if len(d):
            out.append(d)
    if not out:
        return None
    d = pd.concat(out).sort_index()
    d = d[(d.vb > 0) & (d.va > 0) & (d.ask > d.bid)]
    if split_end is not None:
        d = d[d.index <= split_end.tz_convert(d.index.tz)]
    d["mid"] = (d.bid + d.ask) / 2
    d["half"] = (d.ask - d.bid) / 2 / d.mid * BP
    return d[["bid", "ask", "mid", "half"]]


def q1_what_sets_spread(d, name):
    say(f"\n### {name} — Q1 what sets the spread?  (n={len(d):,})")
    h = d.half
    say(f"  half-spread bp: median {h.median():.3f}  mean {h.mean():.3f}  "
        f"p10 {h.quantile(.1):.3f}  p90 {h.quantile(.9):.3f}  max/min ratio "
        f"{h.quantile(.9) / max(h.quantile(.1), 1e-9):.1f}x")
    hr = h.groupby(d.index.hour).median()
    say(f"  by UTC hour  tightest h{int(hr.idxmin())}={hr.min():.3f}  "
        f"widest h{int(hr.idxmax())}={hr.max():.3f}  ratio {hr.max() / hr.min():.1f}x")
    wd = h.groupby(d.index.dayofweek).median()
    say(f"  by weekday (0=Mon): { {int(k): round(v, 3) for k, v in wd.items()} }")
    # how much of the spread is explained by realised volatility vs by the clock?
    rv = (d.mid.pct_change().abs() * BP).rolling(60).mean()
    ok = rv.notna() & h.notna()
    say(f"  corr(half-spread, trailing 60m realised move) = {h[ok].corr(rv[ok]):+.3f}")
    hod = d.index.hour[ok]
    resid = h[ok] - pd.Series(h[ok]).groupby(hod).transform("median").values
    say(f"  corr AFTER removing the hour-of-day median = "
        f"{pd.Series(resid.values).corr(pd.Series(rv[ok].values)):+.3f}   "
        f"(if this collapses, the clock — not volatility — sets the quote)")


def q2_forecastable(d, name):
    say(f"\n### {name} — Q2 is the spread forecastable one step ahead?")
    h60 = d.half.resample("60min").median().dropna()
    if len(h60) < 500:
        return
    say(f"  autocorrelation of hourly median half-spread: "
        f"lag1 {h60.autocorr(1):+.3f}  lag24 {h60.autocorr(24):+.3f}  "
        f"lag168 {h60.autocorr(168):+.3f}")
    # a forecast using ONLY information available before the hour starts
    pred = h60.shift(1).rolling(24 * 5, min_periods=48).median()
    hod = pd.Series(h60.index.hour, index=h60.index)
    seas = h60.shift(1).groupby(hod).transform(
        lambda s: s.rolling(20, min_periods=5).median())
    for nm, f in (("lag-1 value", h60.shift(1)), ("5-day rolling median", pred),
                  ("same-hour history", seas)):
        ok = f.notna() & h60.notna()
        if ok.sum() < 100:
            continue
        r2 = 1 - ((h60[ok] - f[ok]) ** 2).sum() / ((h60[ok] - h60[ok].mean()) ** 2).sum()
        say(f"  point-in-time forecast by {nm:22s}: R2 {r2:+.3f}")
    lo = h60 <= h60.quantile(0.2)
    lo_pred = (seas <= seas.quantile(0.2))
    ok = lo_pred.notna() & lo.notna()
    if ok.sum() > 100:
        hit = float((lo[ok] & lo_pred[ok]).sum() / max(lo_pred[ok].sum(), 1))
        say(f"  predicting the CHEAPEST quintile hour ahead of time: precision {hit:.1%} "
            f"(base rate 20%)")


def q3_opportunity_over_cost(d, name):
    say(f"\n### {name} — Q3 opportunity / cost surface")
    for q in (5, 15, 60, 240):
        m = d.mid.iloc[::q]
        h = d.half.iloc[::q]
        r = (m.pct_change() * BP).dropna()
        fwd = r.shift(-1).abs()
        h = h.reindex(r.index)
        ok = fwd.notna() & h.notna()
        if ok.sum() < 200:
            continue
        ratio = fwd[ok] / (2 * h[ok])
        by_hr = ratio.groupby(ratio.index.hour).median()
        say(f"  {q:>3d}m  E|fwd move|/round-trip: overall {ratio.median():.2f}x   "
            f"best hour h{int(by_hr.idxmax())} {by_hr.max():.2f}x   "
            f"worst hour h{int(by_hr.idxmin())} {by_hr.min():.2f}x")


def q4_adverse_selection(d, name):
    say(f"\n### {name} — Q4 adverse selection: after a WIDE quote, does price move against a taker?")
    q = 5
    m, h = d.mid.iloc[::q], d.half.iloc[::q]
    r = (m.pct_change() * BP).dropna()
    h = h.reindex(r.index)
    nx = r.shift(-1)
    ok = nx.notna() & h.notna()
    st = pd.qcut(h[ok], 5, labels=False, duplicates="drop")
    say("  spread quintile |  fwd |move| bp | signed fwd move after an UP move | round-trip bp")
    for s in sorted(pd.unique(st.dropna())):
        sel = st == s
        up = r[ok][sel] > 0
        say(f"       q{int(s)}        | {nx[ok][sel].abs().mean():>11.3f} | "
            f"{nx[ok][sel][up].mean():>31.4f} | {2 * h[ok][sel].median():>12.3f}")


def q5_asymmetry(d, name):
    say(f"\n### {name} — Q5 bid/ask asymmetry (an inventory tell, invisible in mids)")
    ref = d.mid.rolling(60, min_periods=10).median()
    up = (d.ask - ref) / ref * BP
    dn = (ref - d.bid) / ref * BP
    asym = (up - dn) / (up + dn).replace(0, np.nan)
    say(f"  median asymmetry (ask-side minus bid-side, normalised) {asym.median():+.4f}   "
        f"p10 {asym.quantile(.1):+.4f}  p90 {asym.quantile(.9):+.4f}")
    fwd = (d.mid.shift(-60) / d.mid - 1) * BP
    ok = asym.notna() & fwd.notna()
    if ok.sum() > 1000:
        sub = asym[ok]
        st = pd.qcut(sub, 5, labels=False, duplicates="drop")
        line = []
        for s in sorted(pd.unique(st.dropna())):
            line.append(f"q{int(s)}: {fwd[ok][st == s].mean():+.3f}")
        say(f"  forward 60-min move by asymmetry quintile (bp): " + " | ".join(line))
        say(f"  corr(asymmetry, forward 60m move) = {sub.corr(fwd[ok]):+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-end", default="2025-01-01")
    args = ap.parse_args()
    se = pd.Timestamp(args.split_end, tz="UTC") if args.split_end else None

    say("# EDA — MARKET-MAKER lens (deep pass)")
    say(f"\ndiscovery sample <= {se.date() if se is not None else 'ALL'}; holdout SEALED.")

    pairs = sorted({os.path.basename(f).replace("_bid_1m.parquet", "")
                    for f in glob.glob(os.path.join(DATA, "*_bid_1m.parquet"))})
    for p in pairs:
        d = load_fx(p, se)
        nm = p.upper()
        q1_what_sets_spread(d, nm)
        q2_forecastable(d, nm)
        q3_opportunity_over_cost(d, nm)
        q4_adverse_selection(d, nm)
        q5_asymmetry(d, nm)

    say("\n\n## WTI — 2,127 banked day-files of 1-min bid/ask, previously used only around EIA prints")
    w = load_wti(se)
    if w is not None and len(w) > 10000:
        q1_what_sets_spread(w, "WTI")
        q2_forecastable(w, "WTI")
        q3_opportunity_over_cost(w, "WTI")
        q4_adverse_selection(w, "WTI")
        q5_asymmetry(w, "WTI")

    with open(os.path.join(DATA, "eda_mm.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\nwrote {os.path.join(DATA, 'eda_mm.md')}")
