# =================================================================================================
# x099 CELL 24 — SHIFT 1 AS SPEC, AND A FINER DECISION GRID.
#
# TWO CORRECTIONS TO THE SPEC, both from measurement rather than assumption.
#
# 1. THE STAMP IS SHIFT 1, NOT SHIFT 2. Polling Binance every 10s for 3 minutes (2026-09-06):
#        09:29:45 newest bar 09:25:00 (4.8 min old) ... 09:32:30 (7.5 min) ... 09:32:40 NEW BAR 09:30:00
#    => each 5-min bar publishes ~2.7 min after its stamp; age then cycles 2.7 -> 7.7 min.
#    At a decision time of H+1:00 we use the H:55 reading, published ~H:58 — 2.3 min of margin.
#    Shift 2 (+10 min) was my own safety padding, stricter than the venue actually is. Cell 23's
#    FAIL verdict came from the worst case across BOTH shifts; on shift 1 every rule clears the -15%
#    bar (+1.9% / -7.8% / -12.8%). Shift 1 is adopted. Shift 2 is kept as a stress test, not a spec.
#
# 2. I WAS WRONG ABOUT A 65-MINUTE LAG. resample('1h').last() labels the H:55 bar as H; .shift(1)
#    then reads it at H+1:00 — so the feature is FIVE minutes old at decision time, not 65. The
#    shift is the MINIMUM anti-look-ahead correction, not conservatism. There is no hour of
#    freshness to reclaim, and my "6x too conservative" claim was a misread of our own pipeline.
#
# SO WHAT IS ACTUALLY LEFT: not fresher data — Binance's 5-min grid is the floor — but DECIDING MORE
# OFTEN. We currently look once an hour. Between two looks the belief can cross the threshold and
# cross back, and we never see it. On a finer grid we act sooner after the signal turns. Cell 23
# showed this rule is unusually sensitive to small timing changes, so this is worth measuring.
#
# GRIDS: 60, 30, 15 and 5 minutes. Horizon and MAXH are held in WALL-CLOCK terms (12h forecast,
# 48h cap) and converted to bars per grid, so only the decision cadence changes.
#
# EXPECTATION, stated first: finer should help a little (act sooner on turns) but cost more in
# spread and commission (more round trips). If it helps a lot, the hourly grid was throwing away
# real signal; if it hurts, we are just paying to churn.
#
# SELECTION CARDINALITY: 4 grids x 2 rule settings = 8 new. Running total 1,138.
# TRAIN only. Reuses cell 20 (bayes_filter — grid-agnostic), cell 12 (shrink, tau), cell 1.
# =================================================================================================
from scipy.stats import norm

GRIDS_MIN = [60, 30, 15, 5]
HF_H, MAXH_H = 12, 48                     # wall-clock hours
SETTINGS = [("hold loose", 0.90, 0.65), ("hold tight", 0.90, 0.90)]   # (name, q_in, q_out)

_MET24 = pd.read_parquet(os.path.join(DATA, "btcusdt_metrics_5m.parquet"),
                         columns=["create_time", "count_long_short_ratio"])
_MET24 = _MET24.set_index(pd.to_datetime(_MET24["create_time"], utc=True)).sort_index()
RAW5 = _MET24["count_long_short_ratio"].shift(1)         # <-- SHIFT 1, the adopted spec

_px1 = m1["close"]                                        # 1-minute TRAIN panel from cell 1
if _px1.index.tz is None:
    _px1.index = _px1.index.tz_localize("UTC")
_HSPR = (pd.read_parquet(os.path.join(DATA, "btc_hist_halfspread_hourly.parquet"))["half_bp"] * 2)

print("=" * 120)
print("SPEC: stamp shift 1 (+5 min).  Binance publishes ~2.7 min after stamp; we act with ~2.3 min spare.")
print("=" * 120)
print(f"  1-min price panel: {len(_px1):,} bars  {_px1.index.min()} -> {_px1.index.max()}")
print(f"  metrics (shift 1): {RAW5.notna().sum():,} bars")


def build(gmin):
    """Price, feature and spread multiplier on a gmin-minute decision grid."""
    p = _px1.resample(f"{gmin}min").last().dropna()
    lo = max(p.index.min(), RAW5.dropna().index.min())
    p = p[p.index >= lo]
    g = p.index
    f = RAW5.reindex(RAW5.index.union(g)).ffill().reindex(g)     # freshest available reading
    w = int(round(7 * 24 * 60 / gmin))
    z = (f - f.rolling(w, min_periods=w // 2).mean()) / f.rolling(w, min_periods=w // 2).std()
    sp = _HSPR.reindex(_HSPR.index.union(g)).ffill().reindex(g)
    shape = (sp / float(_HSPR.median())).clip(0.2, 12.0).ffill().fillna(1.0)
    return g, p.values, z.values, shape.values


def run_grid(gmin, q_in, q_out):
    g, P, z, shape = build(gmin)
    n = len(g)
    bars_h = 60 // gmin if gmin <= 60 else 1
    HF = max(1, int(round(HF_H * 60 / gmin)))
    MAXB = max(1, int(round(MAXH_H * 60 / gmin)))
    lg = np.log(P)
    fwd = np.r_[lg[HF:] - lg[:-HF], np.full(HF, np.nan)] * 1e4
    yhat, vv, nobs = bayes_filter(z, fwd, HF, 1.0)

    def cost(i, j):
        s_in = spread_bp(P[i]) * (shape[i] if np.isfinite(shape[i]) else 1.0)
        s_out = spread_bp(P[j]) * (shape[j] if np.isfinite(shape[j]) else 1.0)
        d0, d1 = g[i].normalize(), g[j].normalize()
        nd = (d1 - d0).days
        fri = sum(1 for s in range(nd) if (d0 + pd.Timedelta(days=s + 1)).dayofweek == 5)
        return s_in + s_out + COMM_BP + SWAP_BP * (nd + 2 * fri)

    zin, zout = norm.ppf(q_in), norm.ppf(q_out)
    trades, pos, t = [], None, 0
    while t < n:
        ready = np.isfinite(yhat[t]) and nobs[t] >= 200
        if pos is None:
            if ready:
                c = cost(t, min(t + HF, n - 1))
                sv = np.sqrt(vv[t])
                if (yhat[t] - c) / sv > zin:
                    pos = (t, 1.0)
                elif (-yhat[t] - c) / sv > zin:
                    pos = (t, -1.0)
        else:
            t0, s = pos
            held = t - t0
            stop = held >= MAXB
            if not stop and ready and held >= 1:
                sv = np.sqrt(vv[t])
                c = cost(t, min(t + HF, n - 1))
                still = ((yhat[t] - c) / sv > zout) if s > 0 else ((-yhat[t] - c) / sv > zout)
                stop = not still
            if stop or t == n - 1:
                r = s * (lg[t] - lg[t0]) * 1e4
                cc = cost(t0, t)
                trades.append({"i": t0, "side": s, "hold_h": (t - t0) * gmin / 60.0,
                               "gross": r, "cost": cc, "net": r - cc})
                pos = None
        t += 1
    if len(trades) < 40:
        return None
    T = pd.DataFrame(trades)
    se = T.gross.std(ddof=1) / np.sqrt(len(T))
    mu, _s, p = shrink(np.array([T.net.mean()]), np.array([se]), np.array([T.cost.mean()]), tau)
    span = (g[T.i.values].max() - g[T.i.values].min()).days / 365.25
    yr = g[T.i.values].year
    per = {y: (T.net.values[np.asarray(yr == y)].mean() if (yr == y).sum() >= 30 else np.nan)
           for y in [2020, 2021, 2022, 2023]}
    return {"n": len(T), "tpy": len(T) / max(span, 1e-9), "med_hold": T.hold_h.median(),
            "gross": T.gross.mean(), "cost": T.cost.mean(), "net": T.net.mean(),
            "net_t": T.net.mean() / (T.net.std(ddof=1) / np.sqrt(len(T))),
            "shrunk": mu[0], "p_pos": p[0], "ann": len(T) / max(span, 1e-9) * T.net.mean() / 1e4,
            **per}


print("\n" + "=" * 120)
print("DECISION CADENCE — same rule, same wall-clock horizon and cap; only how often we look changes")
print("=" * 120)
print(f"{'setting':>12}{'grid':>7}{'n':>7}{'trd/yr':>8}{'medhold':>9}{'gross':>9}{'cost':>8}"
      f"{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>8}{'ann%':>8}"
      f"{'2020':>8}{'2021':>8}{'2022':>8}{'2023':>8}")
rows = []
for nm, q_in, q_out in SETTINGS:
    for gm in GRIDS_MIN:
        r = run_grid(gm, q_in, q_out)
        if r is None:
            print(f"{nm:>12}{gm:>6}m{'too few trades':>40}")
            continue
        rows.append({"setting": nm, "grid": gm, **r})
        print(f"{nm:>12}{gm:>6}m{r['n']:>7}{r['tpy']:>8.0f}{r['med_hold']:>9.1f}{r['gross']:>9.2f}"
              f"{r['cost']:>8.2f}{r['net']:>9.2f}{r['net_t']:>7.2f}{r['shrunk']:>9.2f}"
              f"{100*r['p_pos']:>7.1f}%{100*r['ann']:>7.1f}%"
              + "".join(f"{r[y]:>8.1f}" if np.isfinite(r[y]) else f"{'-':>8}"
                        for y in [2020, 2021, 2022, 2023]))
    print()
G24 = pd.DataFrame(rows)

# =================================================================================================
print("=" * 120)
print("--- pre-committed decision rule ---")
for nm, _qi, _qo in SETTINGS:
    g = G24[G24.setting == nm]
    if not len(g):
        continue
    base = g[g.grid == 60]
    if not len(base):
        continue
    b = base.iloc[0]
    better = g[(g.grid != 60) & (g.shrunk > b.shrunk)]
    print(f"  {nm:>12}  hourly: shrunk {b.shrunk:+.2f} (p {100*b.p_pos:.1f}%, {b.tpy:.0f} trd/yr)"
          f"  ->  {len(better)} of {len(g)-1} finer grids beat it")
    for _, r in g[g.grid != 60].iterrows():
        print(f"{'':>16}{r.grid:>4}m: shrunk {r.shrunk:+.2f} ({r.shrunk-b.shrunk:+.2f})  "
              f"cost {r.cost:.2f} ({r.cost-b.cost:+.2f})  {r.tpy:.0f} trd/yr  ann {100*r.ann:.1f}%")
best = G24.loc[G24.shrunk.idxmax()]
print(f"\n  best: {best.setting} on a {best.grid:.0f}-minute grid -> shrunk {best.shrunk:+.2f} bp, "
      f"p {100*best.p_pos:.1f}%, {best.tpy:.0f} trades/yr, {100*best.ann:.1f}%/yr")
fine_wins = (G24[G24.grid != 60].shrunk.max() >
             G24[G24.grid == 60].shrunk.max()) if len(G24) else False
print(f"  VERDICT: {'FINER GRID HELPS' if fine_wins else 'HOURLY IS ENOUGH — finer just pays to churn'}")
print("=" * 120)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
for i, (nm, _a, _b) in enumerate(SETTINGS):
    g = G24[G24.setting == nm].sort_values("grid")
    if len(g):
        ax[0].plot(g.grid, g.shrunk, marker="o", ms=6, lw=2, color=PAL[i], label=nm)
ax[0].set_xscale("log")
ax[0].set_xticks(GRIDS_MIN)
ax[0].set_xticklabels([f"{x}m" for x in GRIDS_MIN])
ax[0].set_xlabel("decision cadence")
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("Does looking more often help?\nspec: stamp shift 1")
ax[0].legend(frameon=False, fontsize=9)

for i, (nm, _a, _b) in enumerate(SETTINGS):
    g = G24[G24.setting == nm].sort_values("grid")
    if len(g):
        ax[1].plot(g.grid, 100 * g.ann, marker="o", ms=6, lw=2, color=PAL[i], label=f"{nm} — %/yr")
        ax[1].plot(g.grid, g.cost, marker="s", ms=4, lw=1.4, ls="--", color=PAL[i],
                   label=f"{nm} — cost bp")
ax[1].set_xscale("log")
ax[1].set_xticks(GRIDS_MIN)
ax[1].set_xticklabels([f"{x}m" for x in GRIDS_MIN])
ax[1].set_xlabel("decision cadence")
ax[1].set_title("Return vs the bill\nmore looks = more round trips")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 24, "decision_cadence")
