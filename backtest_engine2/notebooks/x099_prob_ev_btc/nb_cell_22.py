# =================================================================================================
# x099 CELL 22 — MULTI-STREET: re-decide every hour instead of pre-committing.  ch4 pp.52-53.
#
# Cell 21's "hold longer" pre-committed: onside at 12h -> hold another k hours with the side fixed
# at entry and the signal never consulted again. We paid 8.22 bp/night to carry a position we had
# stopped having an opinion about. That is precisely the mistake ch4 names:
#
#   "Pot odds across multiple streets must be treated together... The focus must be on the TOTAL
#    expectation of the strategy rather than the play on any particular street."
#   "only situations where B wins on the NEXT street count for his immediate pot odds"
#   Example 4.6 — why pre-committing to the later streets (by raising to 'give yourself odds')
#   loses ~$20 of EV against simply calling and deciding again next street.
#
# You call the flop, see the turn, and DECIDE AGAIN. You do not buy the river in advance.
#
# THE FIX. The Bayes filter already updates every hour; cells 20-21 ignored it once a trade was
# open. Here the position is held only while the belief still clears a bar:
#     enter  when  P(edge > cost) > q_in     (as cell 20)
#     hold   while P(edge > cost) > q_out    re-asked EVERY HOUR on the remaining horizon
#     exit   the moment it fails, the belief flips, or MAXH is reached
# Exit time becomes an OUTPUT, not a parameter. q_out <= q_in is deliberate hysteresis: harder to
# start than to continue, so we do not churn on noise.
#
# POSITION STACKING, the problem cell 21 flagged and did not solve: a variable exit means a new
# signal can fire while we are already in. Rule adopted: ONE POSITION AT A TIME. Signals arriving
# while busy are SKIPPED and counted, so the cost of the rule is visible rather than hidden.
#
# COSTS: spread+commission at entry and at exit, swap per night actually held (triple Friday).
# Rent is now paid only on nights the belief still justifies.
#
# BASELINE: the same one-at-a-time machinery with a fixed 12h exit, so the only difference measured
# is re-deciding vs pre-committing. Comparing to cell 20/21 directly would confound the two.
#
# SELECTION CARDINALITY: 2 lambda x 4 q_out x 3 MAXH = 24, plus 2 baselines = 26. Total 1,130.
# Reuses cell 20 (bayes_filter), cell 19 (SHAPE), cell 12 (shrink, tau), cell 10 (VAR, grid, lp,
# px), cell 1 (spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import norm

HF = 12                    # the horizon the belief forecasts
Q_IN = 0.90
LAMS22 = [0.995, 1.0]
Q_OUTS = [0.50, 0.65, 0.75, 0.90]
MAXHS = [12, 24, 48]
_FCACHE = {}


def belief(lam):
    if lam not in _FCACHE:
        x = VAR["retail_ls"]["z7"].values
        xl = pd.Series(x, index=grid).shift(1).values
        fwd = (lp.shift(-HF) - lp).values * 1e4
        _FCACHE[lam] = bayes_filter(xl, fwd, HF, lam)
    return _FCACHE[lam]


def leg_cost(i, j):
    """spread in + spread out + commission + swap for nights actually crossed (triple Friday)."""
    s_in = spread_bp(px.values[i]) * (SHAPE.values[i] if np.isfinite(SHAPE.values[i]) else 1.0)
    s_out = spread_bp(px.values[j]) * (SHAPE.values[j] if np.isfinite(SHAPE.values[j]) else 1.0)
    d0, d1 = grid[i].normalize(), grid[j].normalize()
    nd = (d1 - d0).days
    fri = sum(1 for s in range(nd) if (d0 + pd.Timedelta(days=s + 1)).dayofweek == 5)
    return s_in + s_out + COMM_BP + SWAP_BP * (nd + 2 * fri)


def run22(lam, q_out, maxh, fixed=False):
    """Sequential walk. One position at a time. Exit on belief failure, flip, or maxh."""
    yhat, vv, nobs = belief(lam)
    n = len(grid)
    zin, zout = norm.ppf(Q_IN), norm.ppf(q_out)
    P = px.values
    trades, skipped = [], 0
    t, pos = 0, None
    while t < n:
        ready = np.isfinite(yhat[t]) and nobs[t] >= 200
        if pos is None:
            if ready:
                c_est = leg_cost(t, min(t + HF, n - 1))
                sv = np.sqrt(vv[t])
                if (yhat[t] - c_est) / sv > zin:
                    pos = (t, 1.0)
                elif (-yhat[t] - c_est) / sv > zin:
                    pos = (t, -1.0)
        else:
            t0, s = pos
            held = t - t0
            stop = held >= maxh
            if not fixed and not stop and ready and held >= 1:
                sv = np.sqrt(vv[t])
                c_rem = leg_cost(t, min(t + HF, n - 1))
                still = ((yhat[t] - c_rem) / sv > zout) if s > 0 else ((-yhat[t] - c_rem) / sv > zout)
                stop = not still
            if fixed:
                stop = held >= HF
            if stop or t == n - 1:
                j = t
                r = s * (np.log(P[j]) - np.log(P[t0])) * 1e4
                c = leg_cost(t0, j)
                trades.append({"i": t0, "j": j, "side": s, "hold": j - t0,
                               "gross": r, "cost": c, "net": r - c,
                               "why": ("maxh" if held >= maxh else "belief")})
                pos = None
        if pos is not None and np.isfinite(yhat[t]) and nobs[t] >= 200:
            sv = np.sqrt(vv[t])
            c_est = leg_cost(t, min(t + HF, n - 1))
            if ((yhat[t] - c_est) / sv > zin) or ((-yhat[t] - c_est) / sv > zin):
                skipped += 1
        t += 1
    if len(trades) < 40:
        return None
    T = pd.DataFrame(trades)
    se = T.gross.std(ddof=1) / np.sqrt(len(T))
    m, _s, p = shrink(np.array([T.net.mean()]), np.array([se]), np.array([T.cost.mean()]), tau)
    yr = grid[T.i.values].year
    per = {y: (T.net.values[np.asarray(yr == y)].mean()
               if (yr == y).sum() >= 30 else np.nan) for y in [2020, 2021, 2022, 2023]}
    return {"n": len(T), "skipped": skipped, "med_hold": T.hold.median(),
            "mean_hold": T.hold.mean(), "pct_maxh": 100 * (T.why == "maxh").mean(),
            "gross": T.gross.mean(), "cost": T.cost.mean(), "net": T.net.mean(),
            "net_t": T.net.mean() / (T.net.std(ddof=1) / np.sqrt(len(T))),
            "shrunk": m[0], "p_pos": p[0], **per}


# =================================================================================================
print("=" * 128)
print("BASELINE — same one-at-a-time machinery, FIXED 12h exit (pre-committed, like cells 20-21)")
print("=" * 128)
print(f"{'lambda':>9}{'n':>7}{'skip':>7}{'hold':>7}{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}"
      f"{'shrunk':>9}{'p(>0)':>8}{'2020':>9}{'2021':>9}{'2022':>9}{'2023':>9}")
BASE22 = {}
for lam in LAMS22:
    r = run22(lam, Q_IN, HF, fixed=True)
    if r is None:
        continue
    BASE22[lam] = r
    print(f"{lam:>9.3f}{r['n']:>7}{r['skipped']:>7}{r['med_hold']:>7.0f}{r['gross']:>9.2f}"
          f"{r['cost']:>8.2f}{r['net']:>9.2f}{r['net_t']:>7.2f}{r['shrunk']:>9.2f}"
          f"{100*r['p_pos']:>7.1f}%"
          + "".join(f"{r[y]:>9.1f}" if np.isfinite(r[y]) else f"{'-':>9}"
                    for y in [2020, 2021, 2022, 2023]))

print("\n" + "=" * 128)
print("RE-DECIDING EVERY HOUR — exit when the belief stops clearing q_out, the flip, or MAXH")
print("=" * 128)
print(f"{'lambda':>8}{'q_out':>7}{'MAXH':>6}{'n':>7}{'skip':>7}{'medhold':>9}{'%maxh':>7}"
      f"{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>8}"
      f"{'2020':>8}{'2021':>8}{'2022':>8}{'2023':>8}")
rows = []
for lam in LAMS22:
    for q_out in Q_OUTS:
        for maxh in MAXHS:
            r = run22(lam, q_out, maxh)
            if r is None:
                continue
            rows.append({"lam": lam, "q_out": q_out, "maxh": maxh, **r})
            print(f"{lam:>8.3f}{q_out:>7.2f}{maxh:>6}{r['n']:>7}{r['skipped']:>7}"
                  f"{r['med_hold']:>9.0f}{r['pct_maxh']:>6.0f}%{r['gross']:>9.2f}{r['cost']:>8.2f}"
                  f"{r['net']:>9.2f}{r['net_t']:>7.2f}{r['shrunk']:>9.2f}{100*r['p_pos']:>7.1f}%"
                  + "".join(f"{r[y]:>8.1f}" if np.isfinite(r[y]) else f"{'-':>8}"
                            for y in [2020, 2021, 2022, 2023]))
    print()
R22 = pd.DataFrame(rows)

# =================================================================================================
# VERDICT
# =================================================================================================
print("=" * 128)
print("--- pre-committed decision rule: does RE-DECIDING beat PRE-COMMITTING? ---")
wins = 0
for lam in LAMS22:
    if lam not in BASE22:
        continue
    b = BASE22[lam]
    g = R22[R22.lam == lam]
    better = g[g.shrunk > b["shrunk"]]
    wins += len(better)
    print(f"  lambda={lam}: base shrunk {b['shrunk']:+.2f} (p {100*b['p_pos']:.1f}%, "
          f"hold {b['med_hold']:.0f}h)  ->  {len(better)} of {len(g)} settings beat it")
    if len(better):
        bb = better.loc[better.shrunk.idxmax()]
        print(f"    best: q_out {bb.q_out} MAXH {bb.maxh} -> shrunk {bb.shrunk:+.2f} "
              f"(p {100*bb.p_pos:.1f}%), median hold {bb.med_hold:.0f}h, n {bb.n:.0f}, "
              f"skipped {bb.skipped:.0f}")
best = R22.loc[R22.shrunk.idxmax()]
print(f"\n  best overall: lambda {best.lam} q_out {best.q_out} MAXH {best.maxh} -> "
      f"shrunk {best.shrunk:+.2f} bp, p {100*best.p_pos:.1f}%, n {best.n:.0f}, "
      f"median hold {best.med_hold:.0f}h ({best.pct_maxh:.0f}% hit the cap)")
print(f"  signals skipped while already in a position: {best.skipped:.0f} "
      f"({100*best.skipped/(best.skipped+best.n):.0f}% of all signals) — the cost of one-at-a-time")
verdict = "RE-DECIDING WINS" if wins else "PRE-COMMITTING STANDS — re-deciding bought nothing"
print(f"  VERDICT: {verdict}")
print("=" * 128)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

for i, lam in enumerate(LAMS22):
    g = R22[R22.lam == lam]
    for j, mh in enumerate(MAXHS):
        s = g[g.maxh == mh].sort_values("q_out")
        if len(s):
            ax[0].plot(s.q_out, s.shrunk, marker="o", ms=4, lw=1.8,
                       color=PAL[(i * 3 + j) % len(PAL)], label=f"λ={lam} MAXH={mh}")
    if lam in BASE22:
        ax[0].axhline(BASE22[lam]["shrunk"], color=GRAY, ls="--", lw=1.4,
                      label=f"λ={lam} fixed 12h" if i == 0 else None)
ax[0].set_xlabel("q_out — confidence required to KEEP holding")
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("Re-deciding vs pre-committing\ndashed = fixed 12h exit, same stacking rule")
ax[0].legend(frameon=False, fontsize=7)

sc = ax[1].scatter(R22.med_hold, R22.shrunk, c=R22.q_out, cmap="viridis", s=44)
for lam in LAMS22:
    if lam in BASE22:
        ax[1].scatter([BASE22[lam]["med_hold"]], [BASE22[lam]["shrunk"]], marker="X", s=140,
                      color=PAL[5], zorder=5)
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].set_xlabel("median hold, hours  (an OUTPUT here, not a setting)")
ax[1].set_ylabel("shrunk edge, bp/trade")
ax[1].set_title("Where does the market let us stay?\nX = the fixed-12h baselines")
fig.colorbar(sc, ax=ax[1], label="q_out")

fig.tight_layout()
cellplot(fig, 22, "multi_street")
