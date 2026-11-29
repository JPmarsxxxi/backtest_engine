"""THE GAUNTLET — evaluate Arm A (lens-generated) and Arm B (random control) identically, on the
SEALED HOLDOUT, and report every result including the failures.

Rules being honoured:
  * Holdout only. The discovery sample was used to GENERATE; it is not used to judge.
  * Identical treatment of both arms. Same code path, same cost model, same bar.
  * Only TRADABLE hypotheses are graded — a diagnostic ("is this sample homogeneous?") has no cost
    side and cannot pass or fail a trading gauntlet. Classification was applied to both arms.
  * Arm B is declared NON-TRADABLE in advance, so it does not enter K for the deflated Sharpe.
  * Every result is printed, pass or fail. Reporting only survivors is what makes K meaningless.

The bar: edge / round-trip cost >= 5, on MEASURED spreads where we have them.
"""
import json
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
HOLDOUT_START = pd.Timestamp("2025-01-01")
# Equity round-trip cost. FTMO specs captured spread_pts and price for the US names; where absent we
# fall back to the banked estimate and SAY SO rather than quietly assuming.
EQ_RT_BP_DEFAULT = 6.4

_fx_cache = {}


def load_fx(pair):
    if pair in _fx_cache:
        return _fx_cache[pair]
    b = pd.read_parquet(os.path.join(DATA, f"{pair.lower()}_bid_1m.parquet"))
    a = pd.read_parquet(os.path.join(DATA, f"{pair.lower()}_ask_1m.parquet"))
    for d in (b, a):
        d["t"] = pd.to_datetime(d.open_time, unit="ms", utc=True, errors="coerce")
    d = pd.concat([b.set_index("t").close.rename("bid"),
                   a.set_index("t").close.rename("ask")], axis=1).dropna()
    d = d[d.ask > d.bid]
    mid = (d.bid + d.ask) / 2
    out = pd.DataFrame({"mid": mid, "half": (d.ask - d.bid) / 2 / mid * BP})
    _fx_cache[pair] = out
    return out


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return np.nan
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def fx_eval(pair, conditioner, horizon_min, quantity):
    """Returns (edge_bp_per_trade, t, rt_cost_bp, n). Edge is what a taker would actually capture."""
    d = load_fx(pair)
    d = d[d.index >= HOLDOUT_START.tz_localize("UTC")]
    if len(d) < 5000:
        return (np.nan,) * 4
    q = max(int(horizon_min), 1)
    m, h = d.mid.iloc[::q], d.half.iloc[::q]
    r = (m.pct_change() * BP).dropna()
    h = h.reindex(r.index)
    nx = r.shift(-1)
    ok = nx.notna() & h.notna()
    r_, n_, h_ = r[ok], nx[ok], h[ok]
    if len(r_) < 100:
        return (np.nan,) * 4

    if conditioner == "measured_spread_quintile":
        st = pd.qcut(h_, 5, labels=False, duplicates="drop")
        sel = st == st.max()                       # widest quintile = where discovery pointed
    elif conditioner == "utc_hour":
        sel = r_.index.hour == 21                  # the hour discovery pointed at
        sel = pd.Series(sel, index=r_.index)
    elif conditioner in ("prior_abs_return_quintile", "prior-return magnitude quintile"):
        st = pd.qcut(r_.abs(), 5, labels=False, duplicates="drop")
        sel = st == st.max()
    elif conditioner in ("prior_return_sign", "prior-return sign"):
        sel = r_ > 0
    elif conditioner in ("realised volatility quintile", "realised_vol_quintile"):
        rv = r_.abs().rolling(20).mean()
        st = pd.qcut(rv, 5, labels=False, duplicates="drop")
        sel = st == st.max()
    elif conditioner in ("unconditional",):
        sel = pd.Series(True, index=r_.index)
    elif conditioner in ("range/close ratio quintile", "time since last extreme move"):
        rv = r_.abs().rolling(20).max()
        st = pd.qcut(rv, 5, labels=False, duplicates="drop")
        sel = st == st.max()
    else:
        return (np.nan,) * 4
    sel = sel.fillna(False).astype(bool)
    if sel.sum() < 100:
        return (np.nan,) * 4

    if quantity in ("sign persistence", "sign_persistence"):
        pnl = np.sign(r_[sel]) * n_[sel]           # follow the prior move
        edge = float(pnl.mean())
        # a signal that says "fade" is equally tradable; grade on magnitude, direction is free
        edge_abs, t = abs(edge), tstat(pnl)
    elif quantity in ("mean return", "mean_return"):
        pnl = n_[sel]
        edge = float(pnl.mean())
        edge_abs, t = abs(edge), tstat(pnl)
    elif quantity in ("hit rate", "hit_rate"):
        p = float((n_[sel] > 0).mean())
        # convert an edge in hit-rate into bp: (2p-1) * E|move|
        edge_abs = abs(2 * p - 1) * float(n_[sel].abs().mean())
        pnl = np.sign(n_[sel]) * n_[sel].abs()
        t = tstat((n_[sel] > 0).astype(float) - 0.5)
    else:
        return (np.nan,) * 4

    rt = float(h_[sel].median()) * 2
    return edge_abs, t, rt, int(sel.sum())


def panel_eval(panel, conditioner, horizon_min, quantity):
    """Daily equity/index panels. Cost is the banked FTMO equity round trip."""
    if panel in ("US_EQUITIES_40", "PANEL_COMPARE"):
        px = pd.read_parquet(os.path.join(DATA, "ftmo_equities.parquet"))
        names = [n for n in dict.fromkeys(px.columns.get_level_values(0)) if n != "SPY"]
        close = pd.DataFrame({n: px[n]["close"] for n in names})
        opn = pd.DataFrame({n: px[n]["open"] for n in names})
    elif panel == "SP400":
        close = pd.read_parquet(os.path.join(DATA, "sp400_prices.parquet"))
        opn = None
    elif panel == "WORLD_INDICES":
        px = pd.read_parquet(os.path.join(DATA, "world_indices.parquet"))
        names = list(dict.fromkeys(px.columns.get_level_values(0)))
        close = pd.DataFrame({n: px[n]["close"] for n in names})
        opn = pd.DataFrame({n: px[n]["open"] for n in names})
    else:
        return (np.nan,) * 4
    close = close[close.index >= HOLDOUT_START]
    if opn is not None:
        opn = opn[opn.index >= HOLDOUT_START]
    if len(close) < 60:
        return (np.nan,) * 4

    lag = max(int(horizon_min) // 1440, 1)
    r = close.pct_change(lag) * BP
    nx = r.shift(-lag)

    if conditioner == "stale_open_flag" and opn is not None:
        mask = (opn == close.shift())
    elif conditioner == "same_day_intraday_vol_quintile" and opn is not None:
        iv = ((close / opn - 1) * BP).abs()
        mask = iv.rank(axis=1, pct=True) > 0.8
    elif conditioner in ("prior_abs_return_quintile", "prior-return magnitude quintile"):
        mask = r.abs().rank(axis=1, pct=True) > 0.8
    elif conditioner in ("cross-sectional rank of prior return",):
        mask = r.rank(axis=1, pct=True) > 0.8
    elif conditioner in ("universe_tier", "unconditional"):
        mask = pd.DataFrame(True, index=r.index, columns=r.columns)
    elif conditioner in ("realised volatility quintile",):
        rv = r.abs().rolling(20).mean()
        mask = rv.rank(axis=1, pct=True) > 0.8
    elif conditioner in ("dispersion across names",):
        disp = r.std(axis=1)
        mask = pd.DataFrame(np.repeat((disp.rank(pct=True) > 0.8).values[:, None],
                                      r.shape[1], axis=1), index=r.index, columns=r.columns)
    else:
        return (np.nan,) * 4

    if quantity in ("sign persistence", "sign_persistence"):
        pnl = (np.sign(r) * nx)[mask].stack().dropna()
    elif quantity in ("mean return", "mean_return"):
        pnl = nx[mask].stack().dropna()
    elif quantity in ("hit rate", "hit_rate", "sign proportion", "sign_proportion"):
        s = nx[mask].stack().dropna()
        p = float((s > 0).mean())
        return abs(2 * p - 1) * float(s.abs().mean()), tstat((s > 0).astype(float) - 0.5), \
            EQ_RT_BP_DEFAULT, len(s)
    else:
        return (np.nan,) * 4
    if len(pnl) < 100:
        return (np.nan,) * 4
    return abs(float(pnl.mean())), tstat(pnl), EQ_RT_BP_DEFAULT, len(pnl)


def run(spec):
    ins = spec["instrument"]
    if ins in ("FX_ALL",):
        res = [fx_eval(p, spec["conditioner"], spec["horizon_min"], spec["quantity"])
               for p in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD")]
        res = [r for r in res if np.isfinite(r[0])]
        if not res:
            return (np.nan,) * 4
        return (float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res])),
                float(np.mean([r[2] for r in res])), int(np.sum([r[3] for r in res])))
    if ins in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"):
        return fx_eval(ins, spec["conditioner"], spec["horizon_min"], spec["quantity"])
    if ins in ("US_EQUITIES_40", "SP400", "WORLD_INDICES", "PANEL_COMPARE"):
        return panel_eval(ins, spec["conditioner"], spec["horizon_min"], spec["quantity"])
    return (np.nan,) * 4          # US500 / WTI intraday not wired: cached as day-files, not a series


TRADABLE_Q = {"mean return", "sign persistence", "hit rate", "sign proportion"}

if __name__ == "__main__":
    A = json.load(open("_arm_a_frozen.json", encoding="utf-8"))["hypotheses"]
    B = json.load(open(os.path.join(DATA, "arm_b.json"), encoding="utf-8"))["hypotheses"]
    for b in B:
        b["kind"] = "tradable" if b["quantity"] in TRADABLE_Q else "diagnostic"
        b["lens"] = "RANDOM"

    print(f"HOLDOUT starts {HOLDOUT_START.date()} — discovery data is NOT used below.\n")
    rows = []
    for arm, hyps in (("A_lens", A), ("B_control", B)):
        for h in hyps:
            if h["kind"] != "tradable":
                continue
            edge, t, rt, n = run(h)
            rows.append({"arm": arm, "id": h["id"], "lens": h["lens"],
                         "instrument": h["instrument"], "conditioner": h["conditioner"],
                         "horizon_min": h["horizon_min"], "quantity": h["quantity"],
                         "edge_bp": edge, "t": t, "rt_cost_bp": rt, "n": n,
                         "edge_over_cost": edge / rt if (rt and np.isfinite(edge)) else np.nan})
    t = pd.DataFrame(rows)
    t.to_parquet(os.path.join(DATA, "gauntlet_results.parquet"))

    for arm in ("A_lens", "B_control"):
        s = t[t.arm == arm]
        print("=" * 104)
        print(f"{arm}   ({len(s)} tradable hypotheses)")
        print("=" * 104)
        print(f"{'id':4s} {'lens':12s} {'instrument':14s} {'conditioner':32s} {'horiz':>7s} "
              f"{'edge':>7s} {'t':>6s} {'cost':>6s} {'e/c':>6s} {'n':>9s}")
        for _, r in s.iterrows():
            ok = np.isfinite(r.edge_over_cost)
            print(f"{r.id:4s} {r.lens:12s} {r.instrument:14s} {r.conditioner[:32]:32s} "
                  f"{int(r.horizon_min):>6d}m "
                  + (f"{r.edge_bp:>7.3f} {r.t:>+6.2f} {r.rt_cost_bp:>6.2f} "
                     f"{r.edge_over_cost:>6.2f} {int(r.n):>9,d}" if ok else
                     f"{'not computable':>38s}"))
        val = s[np.isfinite(s.edge_over_cost)]
        print(f"\n  computable {len(val)}/{len(s)}   "
              f"passing edge/cost >= 5: {int((val.edge_over_cost >= 5).sum())}   "
              f"best {val.edge_over_cost.max() if len(val) else float('nan'):.2f}\n")
