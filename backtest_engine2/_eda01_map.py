"""EDA 01 — the map. Where, across everything we own, is there structure worth more than its cost?

Serves four lenses in one sweep (see finding-alphas/lenses.md). NO PRIORS: this asserts nothing and
predicts nothing, it measures and reports. Whatever the map points at is what crosses to kill tests.

  PHYSICIST      what is the characteristic TIME-SCALE? -> every measure repeated across horizons,
                 1 min to 4 h, so scale is a dimension of the map rather than a choice.
  MARKET-MAKER   condition on the MEASURED spread, which is what liquidity providers actually do.
  PHILOSOPHER    the conditioner is a STATE VARIABLE (current half-spread), not a clock. Precedent:
                 #029e, where a point-in-time spread gate flipped a pooled result from -85 to +.
  POKER          everything is reported as edge / round-trip cost, because that ratio is what has
                 killed every idea in the log. Table selection before hand selection.
  STATISTICIAN   moments beyond the mean are reported alongside it. Every dead idea in the log was
                 a conditional-MEAN test; the other moments have never been looked at here.

Edge is measured with no model: for each horizon q, take sign(r_t) and receive r_{t+1}. Positive =
continuation, negative = reversion. That is a realisable trade, not a correlation.

SPLIT is a parameter, never hardcoded — time, instrument, or synthetic. Discovery only here; the
holdout is not touched by this file.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
HORIZONS = [1, 5, 15, 30, 60, 240]        # minutes


def load_pair(name):
    """mid + measured half-spread(bp), 1-min, from the banked BID/ASK files."""
    b = pd.read_parquet(f"{DATA}\\{name}_bid_1m.parquet")
    a = pd.read_parquet(f"{DATA}\\{name}_ask_1m.parquet")
    for d in (b, a):
        d["t"] = pd.to_datetime(d.open_time, unit="ms", utc=True, errors="coerce")
        if d.t.isna().all():
            d["t"] = pd.to_datetime(d.open_time, utc=True, errors="coerce")
    b = b.set_index("t").close.rename("bid")
    a = a.set_index("t").close.rename("ask")
    df = pd.concat([b, a], axis=1).dropna()
    df = df[(df.ask > df.bid)]
    df["mid"] = (df.bid + df.ask) / 2
    df["half_bp"] = (df.ask - df.bid) / 2 / df.mid * BP
    return df[["mid", "half_bp"]]


def sweep(df, label, split_end):
    """One instrument -> rows of (horizon x spread-state) structure, discovery sample only."""
    d = df[df.index <= split_end] if split_end else df
    out = []
    for q in HORIZONS:
        m = d.mid.iloc[::q]
        h = d.half_bp.iloc[::q]
        r = (m.pct_change() * BP).dropna()
        h = h.reindex(r.index)
        if len(r) < 2000:
            continue
        nxt = r.shift(-1)
        ok = nxt.notna() & h.notna()
        r_, n_, h_ = r[ok], nxt[ok], h[ok]
        # spread STATE, computed only from information available at t
        st = pd.qcut(h_, 5, labels=False, duplicates="drop")
        for s in sorted(pd.unique(st.dropna())):
            sel = st == s
            if sel.sum() < 400:
                continue
            edge = float((np.sign(r_[sel]) * n_[sel]).mean())     # bp per trade, sign-follow
            rt = float(h_[sel].median()) * 2                       # round trip, measured
            out.append({
                "instrument": label, "horizon_min": q, "spread_state": int(s),
                "n": int(sel.sum()), "half_bp": float(h_[sel].median()),
                "vol_bp": float(r_[sel].std()),
                "edge_bp": edge, "t": edge / (n_[sel].std() / np.sqrt(sel.sum())),
                "edge_over_cost": edge / rt if rt > 0 else np.nan,
                "skew": float(r_[sel].skew()), "kurt": float(r_[sel].kurt()),
            })
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-end", default=None,
                    help="last timestamp of the DISCOVERY sample; everything after is sealed. "
                         "Omit to use all data (e.g. when the input is synthetic).")
    ap.add_argument("--out", default=f"{DATA}\\eda01_map.parquet")
    args = ap.parse_args()
    split_end = pd.Timestamp(args.split_end, tz="UTC") if args.split_end else None

    pairs = sorted({os.path.basename(f).replace("_bid_1m.parquet", "")
                    for f in glob.glob(f"{DATA}\\*_bid_1m.parquet")})
    print(f"instruments with 1-min BID/ASK: {pairs}")
    print(f"discovery sample: {'ALL DATA' if split_end is None else f'<= {split_end}'}\n")

    rows = []
    for p in pairs:
        try:
            df = load_pair(p)
        except Exception as e:
            print(f"  {p:10s} SKIP {type(e).__name__}: {str(e)[:50]}")
            continue
        got = sweep(df, p.upper(), split_end)
        rows += got
        print(f"  {p.upper():10s} {len(df):>9,d} min  "
              f"{df.index.min().date()} -> {df.index.max().date()}  "
              f"median half-spread {df.half_bp.median():.2f} bp   cells {len(got)}")

    t = pd.DataFrame(rows)
    t.to_parquet(args.out)
    print(f"\nsaved {args.out}   {len(t)} cells")

    print("\n" + "=" * 96)
    print("THE MAP — strongest |edge/cost| cells (discovery sample; NOTHING is claimed here)")
    print("=" * 96)
    top = t.reindex(t.edge_over_cost.abs().sort_values(ascending=False).index).head(20)
    print(f"{'instrument':10s} {'horiz':>6s} {'sprd':>5s} {'n':>8s} {'half_bp':>8s} {'edge_bp':>9s} "
          f"{'t':>7s} {'edge/cost':>10s} {'skew':>7s}")
    for _, r in top.iterrows():
        print(f"{r.instrument:10s} {int(r.horizon_min):>5d}m {int(r.spread_state):>5d} "
              f"{int(r.n):>8,d} {r.half_bp:>8.2f} {r.edge_bp:>+9.3f} {r.t:>+7.2f} "
              f"{r.edge_over_cost:>+10.3f} {r['skew']:>+7.2f}")   # r['skew'], not r.skew — the
        # attribute resolves to the Series METHOD and formats as a bound method, not a number.

    print("\nby horizon (median across instruments and spread states):")
    g = t.groupby("horizon_min").agg(edge_bp=("edge_bp", "median"),
                                     eoc=("edge_over_cost", "median"),
                                     t=("t", "median"))
    print(g.round(4).to_string())
    print("\nby spread state (0 = tightest quintile, 4 = widest):")
    g2 = t.groupby("spread_state").agg(edge_bp=("edge_bp", "median"),
                                       eoc=("edge_over_cost", "median"),
                                       t=("t", "median"), skew=("skew", "median"))
    print(g2.round(4).to_string())
    print(f"\ncells with |edge/cost| >= 5: {int((t.edge_over_cost.abs() >= 5).sum())} of {len(t)}")
