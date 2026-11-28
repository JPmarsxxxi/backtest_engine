# =================================================================================================
# x099 CELL 2 — WALK-FORWARD probability forecast over TWO axes, then check it against reality.
#
# The user's spec:
#   "at day 1 calculate the probability of btc going up down sideways (3 probs) on day 2 with all
#    info and data WITHOUT LOOKING AT DAY 2, then after that check day 2 did actually move with
#    what the prob said"
#
# TWO DIFFERENT AXES — these were conflated in an earlier draft and the user caught it:
#   HORIZON   how far ahead we forecast          1h, 6h, 12h, 24h
#   LOOKBACK  how much past history we count     1mo, 3mo, 1yr, expanding
# Lookback is specified in CALENDAR time and converted to bars per horizon, so "1 month" means the
# same span of history at every horizon — but a different NUMBER of observations, which is the point:
#   1 month of history = 30 bars at 24h, but 720 bars at 1h.
#   Standard error of a proportion is 0.5/sqrt(n_obs), so the same history is ~4.9x tighter at 1h.
#   Finer horizons do not just add resolution, they make short lookbacks measurable at all.
#
# DECISION RULE, pre-committed before running:
#   SUPPORTED    >=1 combo has Brier skill > 0 vs the hindsight constant AND a calibration slope
#                whose CI excludes 0 — AND the count of winners is more than the ~1-2 of 16 that
#                would be expected by chance alone.
#   REFUTED      every skill score <= 0 AND every forecast is effectively flat (P(up) sd < 1.0pp).
#   INCONCLUSIVE otherwise, including "one or two marginal winners out of 16", which is noise.
#
# SELECTION CARDINALITY: 4 horizons x 4 lookbacks = 16. Recorded in TRIALS.md. With 16 combos some
# will beat the benchmark by luck; the count of winners is therefore reported, not just the best.
#
# Reuses from cell 1: m1, spread_bp, COMM_BP, SWAP_BP, wilson, np, pd, plt, cellplot, PAL, GRAY.
# TRAIN only.
# =================================================================================================
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from cellplot import DIV

HORIZONS = [("1h", "1h", 24), ("6h", "6h", 4), ("12h", "12h", 2), ("24h", "24h", 1)]  # label, rule, bars/day
LOOKBACKS = [("1mo", 30), ("3mo", 90), ("1yr", 365), ("expanding", None)]             # label, calendar days

rolls = pd.date_range(m1.index.min().normalize(),
                      m1.index.max().normalize() + pd.Timedelta(days=1),
                      freq="D", tz="UTC") + pd.Timedelta(hours=22)   # FTMO rollover, 00:00 EET


def walk_forward(y_arr, L_bars):
    """P(class) for every bar, from a Dirichlet(1,1,1) posterior over the preceding L_bars only.

    Vectorised with cumulative counts. The forecast stored at index t+1 is built from y[lo:t+1],
    so the bar being predicted is never inside the window that produced its own forecast.
    """
    n = len(y_arr)
    onehot = np.zeros((n, 3))
    onehot[np.arange(n), y_arr] = 1
    cum = np.vstack([np.zeros(3), np.cumsum(onehot, axis=0)])        # cum[i] = counts of first i bars
    t = np.arange(n - 1)
    hi = t + 1
    lo = np.zeros_like(hi) if L_bars is None else np.maximum(0, hi - L_bars)
    counts = cum[hi] - cum[lo]
    n_win = (hi - lo)[:, None]
    P = np.full((n, 3), np.nan)
    P[t + 1] = (counts + 1) / (n_win + 3)
    return P


# =================================================================================================
# 1. Build every horizon: returns, per-bar cost, and the three cost-aware outcome classes
# =================================================================================================
H = {}
for label, rule, bars_per_day in HORIZONS:
    s = m1["close"].resample(rule).last().dropna()
    r = s.pct_change().dropna()
    t1, t0 = r.index, s.index[:-1]
    n_roll = np.searchsorted(rolls, t1, "right") - np.searchsorted(rolls, t0, "right")
    p_in, p_out = s.values[:-1], s.values[1:]
    c_bp = spread_bp(p_in) + spread_bp(p_out) + COMM_BP + SWAP_BP * n_roll
    rbp = r.values * 1e4
    yy = np.where(rbp > c_bp, 0, np.where(rbp < -c_bp, 2, 1))
    H[label] = {"dates": t1, "rbp": rbp, "cost": c_bp, "y": yy, "bpd": bars_per_day}
    print(f"{label:>4}: {len(yy):>6,} bars   cost {c_bp.mean():5.2f} bp   med|move| {np.median(np.abs(rbp)):7.2f} bp"
          f"   up {100*(yy==0).mean():5.2f}% side {100*(yy==1).mean():5.2f}% down {100*(yy==2).mean():5.2f}%")

# --- look-ahead audit: recompute one forecast by hand and assert it matches -----------------------
_yy, _L, _t = H["24h"]["y"], 90, 500
_P = walk_forward(_yy, _L)
_manual = (np.bincount(_yy[_t - _L:_t], minlength=3) + 1) / (_L + 3)
assert np.allclose(_P[_t], _manual), "LOOK-AHEAD: forecast does not match a hand recompute"
print(f"\nlook-ahead audit PASSED: forecast for bar {_t} uses bars {_t-_L}..{_t-1}, never bar {_t}")

# =================================================================================================
# 2. Score every (horizon, lookback) combo against a hindsight-constant benchmark
# =================================================================================================
rows, rel, keep = [], {}, {}
for hlabel, _, _ in HORIZONS:
    d = H[hlabel]
    yy, bpd = d["y"], d["bpd"]
    warm = 365 * bpd                                   # one year of bars: all lookbacks comparable
    idx = np.arange(warm, len(yy))
    y_ev = yy[idx]
    Y = np.zeros((len(idx), 3))
    Y[np.arange(len(idx)), y_ev] = 1
    const = Y.mean(axis=0)
    brier_const = float(np.mean(np.sum((np.tile(const, (len(idx), 1)) - Y) ** 2, axis=1)))

    for llabel, days in LOOKBACKS:
        L = None if days is None else days * bpd
        P = walk_forward(yy, L)[idx]
        brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
        pup = P[:, 0]
        up_act = (y_ev == 0).astype(float)
        X = np.c_[np.ones(len(pup)), pup]
        beta, *_ = np.linalg.lstsq(X, up_act, rcond=None)
        resid = up_act - X @ beta
        se = np.sqrt((resid @ resid / (len(pup) - 2)) * np.linalg.inv(X.T @ X)[1, 1])
        rows.append({"horizon": hlabel, "lookback": llabel,
                     "n_obs": len(idx), "L_bars": (L if L else len(yy)),
                     "SE_pp": 100 * 0.5 / np.sqrt(L if L else len(yy)),
                     "skill": 1 - brier / brier_const, "Brier": brier,
                     "Pup_sd_pp": 100 * pup.std(), "slope": beta[1], "slope_se": se,
                     "slope_sig": bool(abs(beta[1]) - 1.96 * se > 0)})
        keep[(hlabel, llabel)] = (P, y_ev, idx, d)

s = pd.DataFrame(rows)
piv = s.pivot(index="horizon", columns="lookback", values="skill").reindex(
    index=[h[0] for h in HORIZONS], columns=[l[0] for l in LOOKBACKS])
print("\nBRIER SKILL vs a hindsight constant  (>0 = beats a benchmark that was allowed to peek)")
print(piv.round(5).to_string())
print("\nFULL SCORES")
print(s.set_index(["horizon", "lookback"]).round(4).to_string())

n_win = int((s.skill > 0).sum())
n_win_sig = int(((s.skill > 0) & s.slope_sig).sum())
print(f"\ncombos beating the constant: {n_win} of {len(s)}   "
      f"of which calibration slope also significant: {n_win_sig}")

# =================================================================================================
# 3. Reliability — group bars by what was forecast, check what actually happened.
#    Printed for the three best combos by skill, plus 24h/1yr as a fixed reference.
# =================================================================================================
show = list(s.sort_values("skill", ascending=False).head(3)[["horizon", "lookback"]].itertuples(index=False, name=None))
if ("24h", "1yr") not in show:
    show.append(("24h", "1yr"))
print("\nRELIABILITY — forecast vs what actually happened")
for combo in show:
    P, y_ev, idx, d = keep[combo]
    pup, up_act = P[:, 0], (y_ev == 0)
    try:
        b = pd.qcut(pup, 5, labels=False, duplicates="drop")
    except ValueError:
        b = np.zeros(len(pup), dtype=int)
    tb = []
    for bb in np.unique(b):
        m = b == bb
        k, nn = int(up_act[m].sum()), int(m.sum())
        lo_, hi_ = wilson(k, nn)
        tb.append((100 * pup[m].mean(), 100 * k / nn, lo_, hi_, nn))
    rel[combo] = tb
    print(f"\n  {combo[0]} / {combo[1]}")
    print(f"    {'forecast%':>10}{'actual%':>10}{'95% CI':>18}{'n':>8}")
    for f_, a_, lo_, hi_, nn in tb:
        print(f"    {f_:>10.2f}{a_:>10.2f}   [{lo_:5.1f},{hi_:5.1f}]{nn:>8}   {'ok' if lo_ <= f_ <= hi_ else 'MISS'}")

# =================================================================================================
# 4. Verdict
# =================================================================================================
flat = bool((s.Pup_sd_pp < 1.0).all())
verdict = ("SUPPORTED" if (n_win_sig >= 3) else
           ("REFUTED" if (n_win == 0 and flat) else "INCONCLUSIVE"))
print("\n--- pre-committed decision rule ---")
print(f"  combos beating constant WITH significant slope .. {n_win_sig} of {len(s)}  (need >2 to clear chance)")
print(f"  all forecasts effectively flat (sd < 1.0pp) .... {flat}")
print(f"  VERDICT: {verdict}")

# =================================================================================================
# 5. DESCRIPTIVE ONLY, not part of the rule: act on the forecast every bar (long if P(up)>P(down),
#    else short), net of that bar's cost. A positive number is one unoptimised reading on TRAIN.
# =================================================================================================
print("\n[descriptive, not the test] acting on the forecast every bar, net of cost, bp/bar:")
for hlabel, _, _ in HORIZONS:
    out = []
    for llabel, _ in LOOKBACKS:
        P, y_ev, idx, d = keep[(hlabel, llabel)]
        side = np.where(P[:, 0] > P[:, 2], 1.0, -1.0)
        net = side * d["rbp"][idx] - d["cost"][idx]
        sh = net.mean() / net.std() * np.sqrt(365 * d["bpd"]) if net.std() > 0 else np.nan
        out.append(f"{llabel} {net.mean():+6.2f} (Sh {sh:+5.2f})")
    print(f"  {hlabel:>4}: " + "   ".join(out))

# =================================================================================================
# 6. Plot
# =================================================================================================
cmap = LinearSegmentedColormap.from_list("skill", [DIV[2], DIV[1], DIV[0]])
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
sns.heatmap(piv, annot=True, fmt=".4f", cmap=cmap, center=0, ax=ax[0],
            cbar_kws={"label": "Brier skill vs hindsight constant"}, linewidths=.5, linecolor="white")
ax[0].set_title(f"Does a walk-forward probability beat a constant?\n{n_win} of {len(s)} combos above zero, "
                f"{n_win_sig} with a significant calibration slope")
ax[0].set_xlabel("lookback (history counted)")
ax[0].set_ylabel("horizon (how far ahead)")

lo_ = min(min(t[0] for t in rel[c]) for c in rel) - 2
hi_ = max(max(t[0] for t in rel[c]) for c in rel) + 2
ax[1].plot([lo_, hi_], [lo_, hi_], color=GRAY, ls="--", lw=1.2, label="perfect calibration")
for i, combo in enumerate(rel):
    tb = rel[combo]
    ax[1].errorbar([t[0] for t in tb], [t[1] for t in tb],
                   yerr=[[t[1] - t[2] for t in tb], [t[3] - t[1] for t in tb]],
                   marker="o", capsize=3, lw=1.4, color=PAL[i], label=f"{combo[0]}/{combo[1]}")
ax[1].set_xlabel("forecast P(up), %")
ax[1].set_ylabel("what actually happened, %")
ax[1].set_title("Did it move the way the probability said?\npoints on the dashed line = the forecast was right")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 2, "walkforward_two_axes")
