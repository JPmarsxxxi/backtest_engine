# =================================================================================================
# x099 CELL 14 — THE INDIFFERENCE THRESHOLD.   Chen & Ankenman ch11 p.114, ch12 pp.121-123.
#
# Every entry rule so far used a top/bottom 20% quintile. I picked 20%. It is not derived from
# anything and it never moves. That is the poker equivalent of "I shove the top fifth of hands
# because a fifth sounds about right."
#
# The book does not rank hands and pick the good ones. It finds the hand where the two options are
# worth THE SAME, and plays everything better:
#   "at the thresholds between one action and the next, the player will be indifferent"   (ch11)
#   <Y, jam|y> = (x)(-S) + (1-x)(+1)  set equal to  <Y, fold> = -1/2   ->   x = 3/(2+2S)   (12.1)
#   and the answer   y = 3S/(1+S)^2   (12.3)   contains NO card term — only the STACK.
#   S=5 -> play 42%.  S=10 -> 25%.  S=1e6 -> ~0%.
#
# OUR INDIFFERENCE POINT.  EV(trade) = EV(no trade) = 0, so
#       trade iff  |E[return | feature]|  >  cost
# and the side is sign(E[return]). Nothing is chosen; the cutoff falls out.
#
# OUR "STACK" MOVES.  Cost is ~fixed in bp; how far price travels is not (cell 1: cost is 8.6% of a
# median day). Same trade, same fee, different terms — so per eq 12.3 the cutoff should move.
#
# THREE RULES, same feature, same costs, same non-overlapping spacing:
#   A  QUINTILE      cell 10's rule. Fixed top/bottom 20%. The baseline I invented.
#   B  INDIFFERENCE  trade iff |E[r]| > cost, with E[r] fit WALK-FORWARD in bp.
#   C  INDIFFERENCE, VOL-SCALED   same, but E[r] is fit in units of trailing vol and multiplied
#      back by current vol — so the expected edge breathes with conditions. This is the eq-12.3
#      "the threshold moves with the terms" version.
#
# NO LOOK-AHEAD, and this is the trap in B/C: fitting E[r] needs REALISED forward returns, so at
# entry i the fit may only use pairs (x_j, y_j) with j <= i - H. Enforced by construction with
# cumulative sums, and asserted.
#
# SELECTION CARDINALITY: 2 windows x 2 horizons x 3 rules = 12 new combos. Running total 1,014.
#
# Reuses cell 10 (VAR, grid, lp, px), cell 12 (shrink, tau), cell 1 (spread_bp, COMM_BP, SWAP_BP,
# cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
MIN_FIT = 500          # minimum realised pairs before the rule is allowed to trade


def cost_at(idx, H):
    """Round-trip cost in bp for a H-hour hold entered at idx. Uses the entry price for both legs
    at decision time; the accounting below re-charges with the true exit price."""
    xe = np.minimum(idx + H, len(px) - 1)
    nd = np.asarray((grid[xe].normalize() - grid[idx].normalize()).days)
    roll = (nd > 0).astype(float) + np.maximum(nd - 1, 0)
    return spread_bp(px.values[idx]) + spread_bp(px.values[xe]) + COMM_BP + SWAP_BP * roll, xe


def walkforward_fit(x, y, H, valid):
    """E[y | x] from an expanding OLS using ONLY pairs whose forward window closed before the bar.

    Returns (a, b, n_used) per bar. Cumulative sums make it O(n); the shift(H) is what enforces
    that y_j was fully realised before we use it.
    """
    ok = valid & np.isfinite(x) & np.isfinite(y)
    xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    c = ok.astype(float)
    S1 = np.concatenate([[0], np.cumsum(c)])
    Sx = np.concatenate([[0], np.cumsum(xs)])
    Sy = np.concatenate([[0], np.cumsum(ys)])
    Sxx = np.concatenate([[0], np.cumsum(xs * xs)])
    Sxy = np.concatenate([[0], np.cumsum(xs * ys)])
    n = len(x)
    a = np.full(n, np.nan); b = np.full(n, np.nan); used = np.zeros(n)
    cut = np.arange(n) - H                       # last index whose forward return is known at i
    good = cut > 0
    k = np.clip(cut, 0, None)
    N, sx, sy, sxx, sxy = S1[k], Sx[k], Sy[k], Sxx[k], Sxy[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        den = N * sxx - sx * sx
        bb = np.where(den != 0, (N * sxy - sx * sy) / den, np.nan)
        aa = np.where(N > 0, (sy - bb * sx) / N, np.nan)
    m = good & (N >= MIN_FIT) & np.isfinite(bb)
    a[m], b[m], used[m] = aa[m], bb[m], N[m]
    return a, b, used


def run(feature, window, H, rule):
    x = VAR[feature][window].values
    xl = pd.Series(x, index=grid).shift(1).values          # lag 1h, as established in cell 10
    fwd = (lp.shift(-H) - lp).values * 1e4
    valid = np.isfinite(xl) & np.isfinite(fwd)

    if rule == "A":
        s = pd.Series(xl, index=grid)
        w = 90 * 24
        hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(0.8)
        lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(0.2)
        side = np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))
        ready = np.isfinite(hi.values) & np.isfinite(lo.values)
        exp_r = np.full(len(x), np.nan)
    else:
        if rule == "B":
            a, b, used = walkforward_fit(xl, fwd, H, valid)
            exp_r = a + b * xl
        else:                                              # C — fit in vol units, scale back
            rv = (pd.Series(lp, index=grid).diff().rolling(24).std() * 1e4 * np.sqrt(H)).values
            yv = np.where(np.isfinite(rv) & (rv > 0), fwd / rv, np.nan)
            a, b, used = walkforward_fit(xl, yv, H, valid & np.isfinite(yv))
            exp_r = (a + b * xl) * rv
        ready = np.isfinite(exp_r) & (used >= MIN_FIT)
        side = np.zeros(len(x))

    idx_all = np.where(valid & ready)[0]
    idx_all = idx_all[idx_all % H == 0]                    # non-overlapping, fixed clock
    if len(idx_all) < 40:
        return None
    cst_all, _ = cost_at(idx_all, H)

    if rule == "A":
        take = side[idx_all] != 0
        sd = side[idx_all]
    else:
        take = np.abs(exp_r[idx_all]) > cst_all            # <-- THE INDIFFERENCE POINT
        sd = np.sign(exp_r[idx_all])

    idx = idx_all[take]
    if len(idx) < 40:
        return None
    sd = sd[take]
    cst, xe = cost_at(idx, H)
    gr = sd * fwd[idx]
    net = gr - cst
    se = gr.std(ddof=1) / np.sqrt(len(gr))
    mu, sdv, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)
    return {"n_opportunities": len(idx_all), "n": len(idx), "selectivity": 100 * len(idx) / len(idx_all),
            "gross": gr.mean(), "cost": cst.mean(), "net": net.mean(),
            "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "shrunk": mu[0], "p_pos": p[0],
            "thr_bp": np.nanmedian(cst_all) if rule != "A" else np.nan,
            "exp_r": exp_r, "idx_all": idx_all, "cst_all": cst_all}


# --- look-ahead audit -------------------------------------------------------------------------------
xa = VAR["retail_ls"]["z7"].values
fa = (lp.shift(-6) - lp).values * 1e4
_a, _b, _u = walkforward_fit(pd.Series(xa, index=grid).shift(1).values, fa, 6,
                             np.isfinite(xa) & np.isfinite(fa))
first = int(np.argmax(np.isfinite(_b)))
assert _u[first] >= MIN_FIT, "fit fired before MIN_FIT pairs"
assert np.all(np.diff(_u[np.isfinite(_b)]) >= 0), "fit sample must only grow"
print(f"look-ahead audit PASSED — first tradeable bar {grid[first]}, built on {int(_u[first])} "
      f"pairs all of whose forward windows closed before it")

# --- run ----------------------------------------------------------------------------------------------
print("\n" + "=" * 118)
print("A = my invented 20% quintile   B = derived indifference   C = indifference, terms move (eq 12.3)")
print("=" * 118)
print(f"{'feature':>12}{'win':>5}{'H':>4}{'rule':>6}{'chances':>9}{'traded':>8}{'select%':>9}"
      f"{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
res, keep = [], {}
for window in ["z7", "d1"]:
    for H in [6, 12]:
        for rule in ["A", "B", "C"]:
            r = run("retail_ls", window, H, rule)
            if r is None:
                print(f"{'retail_ls':>12}{window:>5}{H:>4}{rule:>6}{'too few trades':>50}")
                continue
            keep[(window, H, rule)] = r
            res.append({"window": window, "H": H, "rule": rule,
                        **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}})
            print(f"{'retail_ls':>12}{window:>5}{H:>4}{rule:>6}{r['n_opportunities']:>9}{r['n']:>8}"
                  f"{r['selectivity']:>8.1f}%{r['gross']:>9.2f}{r['cost']:>8.2f}{r['net']:>9.2f}"
                  f"{r['net_t']:>7.2f}{r['shrunk']:>9.2f}{100*r['p_pos']:>8.1f}%")
R14 = pd.DataFrame(res)

# --- head to head ---------------------------------------------------------------------------------------
print("\n" + "=" * 118)
print("DID DERIVING THE THRESHOLD BEAT PICKING ONE?")
print("=" * 118)
print(f"{'cell':>16}{'A quintile':>26}{'B indifference':>26}{'C terms-move':>26}")
for window in ["z7", "d1"]:
    for H in [6, 12]:
        g = R14[(R14.window == window) & (R14.H == H)].set_index("rule")
        cols = []
        for rule in ["A", "B", "C"]:
            if rule in g.index:
                q = g.loc[rule]
                cols.append(f"{q.shrunk:+.2f}bp p{100*q.p_pos:.0f}% sel{q.selectivity:.0f}%")
            else:
                cols.append("-")
        print(f"{window+' '+str(H)+'h':>16}" + "".join(f"{c:>26}" for c in cols))

wins = 0
for window in ["z7", "d1"]:
    for H in [6, 12]:
        g = R14[(R14.window == window) & (R14.H == H)].set_index("rule")
        if "A" in g.index and g.drop("A").shrunk.max() > g.loc["A"].shrunk:
            wins += 1
print(f"\n  cells where a DERIVED threshold beat the invented 20%: {wins} of 4")
best = R14.loc[R14.shrunk.idxmax()]
print(f"  best overall: rule {best.rule}, {best.window} {best.H}h — "
      f"trades {best.selectivity:.0f}% of chances, shrunk {best.shrunk:+.2f} bp, p(>0) {100*best.p_pos:.1f}%")

# --- how often does the derived rule say DON'T PLAY? --------------------------------------------------------
print("\n" + "=" * 118)
print("THE eq-12.3 QUESTION — does the cutoff actually move, and when does it say fold?")
print("=" * 118)
k = ("z7", 6, "C") if ("z7", 6, "C") in keep else list(keep)[-1]
r = keep[k]
e, ia, ca = np.abs(r["exp_r"][r["idx_all"]]), r["idx_all"], r["cst_all"]
yr = grid[ia].year
print(f"  using {k[0]} {k[1]}h rule {k[2]}")
print(f"{'year':>8}{'chances':>10}{'traded':>9}{'select%':>10}{'median |E[r]|':>15}{'median cost':>13}")
for y in sorted(set(yr)):
    m = yr == y
    if m.sum() < 20:
        continue
    print(f"{y:>8}{m.sum():>10}{int((e[m]>ca[m]).sum()):>9}{100*(e[m]>ca[m]).mean():>9.1f}%"
          f"{np.nanmedian(e[m]):>15.2f}{np.nanmedian(ca[m]):>13.2f}")
print(f"\n  overall it declines {100*(1-(e>ca).mean()):.1f}% of chances — the poker answer to bad terms")

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

lbl = [f"{r.window} {r.H}h" for _, r in R14[R14.rule == "A"].iterrows()]
xx = np.arange(len(lbl))
w_ = 0.26
for i, (rule, col, nm) in enumerate([("A", GRAY, "A quintile (invented)"),
                                     ("B", PAL[0], "B indifference"),
                                     ("C", PAL[2], "C terms move")]):
    g = R14[R14.rule == rule]
    vals = [g[(g.window == l.split()[0]) & (g.H == int(l.split()[1][:-1]))].shrunk.max()
            if len(g[(g.window == l.split()[0]) & (g.H == int(l.split()[1][:-1]))]) else np.nan
            for l in lbl]
    ax[0].bar(xx + (i - 1) * w_, vals, width=w_, color=col, label=nm)
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx)
ax[0].set_xticklabels(lbl)
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("Derived threshold vs the one I picked\nafter shrinkage, identical costs")
ax[0].legend(frameon=False, fontsize=8)

ax[1].scatter(ca, e, s=8, alpha=.35,
              c=[PAL[0] if a > b_ else GRAY for a, b_ in zip(e, ca)])
lim = [0, np.nanpercentile(np.concatenate([e[np.isfinite(e)], ca]), 99)]
ax[1].plot(lim, lim, color=PAL[5], lw=1.8, ls="--", label="indifference line: |E[r]| = cost")
ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel("cost at that bar, bp  (our 'stack')")
ax[1].set_ylabel("expected move, bp")
ax[1].set_title(f"Every chance we were offered\nblue = above the line = play   grey = fold "
                f"({100*(1-(e>ca).mean()):.0f}%)")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 14, "indifference_threshold")
