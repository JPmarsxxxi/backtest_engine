# =================================================================================================
# x099 CELL 20 — BAYESIAN INFERENCE.  The half of ch3 we never built.   Chen & Ankenman pp.37-41.
#
# Cells 8/12/17 used ch3's SHRINKAGE (judging a measured result). This is ch3's INFERENCE — a belief
# carried forward and updated by each observation, which is what the user actually proposed in the
# second message of this arc ("updating priors").
#
#   prior 10% maniac -> he raises -> 47% -> he raises -> 87%.
#   The posterior becomes the next prior. You never recompute from scratch.
#   "maximizing EV means taking advantage of all the information we have at our disposal and not
#    necessarily waiting for confirmation that the information is reliable"      (03:436)
#   "But beware! This adjustment is open to exploitation by players who will sit down in a game and
#    play very differently from their usual style in an attempt to induce significant adjustments"
#                                                                                (03:447)
# So: update fast, but not so fast you chase noise. That is a dial (lambda), not a choice.
#
# WHY RULE B IS NOT THIS. Rule B refits OLS over ALL past bars, every bar weighted equally — a 2020
# bar counts as much as yesterday's. It has no notion of "recent" and no notion of its own error.
# 2022 is what that costs: 57.9 / 22.0 / 5.3 / 60.0 bp by year.
#
# THE MODEL      r_t = a + b*x_t + eps,   theta=(a,b)' ~ N(m_t, P_t),  z_t=(1,x_t)'
#   P_minus = P/lambda                      forgetting: inflate uncertainty each step
#   S = z' P_minus z + s2                   predictive variance
#   K = P_minus z / S                       gain — big when unsure, small when settled
#   m += K*(r - z'm)                        nudge by the SURPRISE only
#   P  = (I - K z') P_minus
#   s2 updated by the same forgetting on squared residuals.
#
# THE DECISION, and this is the second half of the idea: trade on the WHOLE belief, not its centre.
#   yhat = z'm            v = z' P z
#   long  if P(z'theta >  c) > q   <=>  (yhat - c)/sqrt(v) > Phi^-1(q)
#   short if P(z'theta < -c) > q   <=>  (-yhat - c)/sqrt(v) > Phi^-1(q)
# This folds ch3 into ch11's indifference point: cell 14 solved the cutoff assuming the estimate was
# exact; this solves it UNDER UNCERTAINTY. Trade wide when confident, narrow when not.
#
# RULE B IS THE CORNER lambda=1, q=0.5 (Phi^-1(0.5)=0 => |yhat|>c). So the comparison is exact and
# any gain must come from moving off that corner. If nothing beats it, the machinery bought nothing.
#
# NO LOOK-AHEAD: at bar t we fold in only observations whose forward window closed at or before t-H.
# m_0=(0,0) and P_0 diffuse — we start believing there is no edge and are not confident about that.
#
# WHAT COUNTS AS WORKING: 2022 improves AND 2020/2021/2023 do not get worse. A bigger headline that
# just moves profit between years is not a result.
#
# SELECTION CARDINALITY: 4 lambda x 4 q x 2 horizons = 32 new. Running total 1,094.
# Costs are cell 19's (point-in-time spread + triple-Friday swap).
# Reuses cell 19 (cost_dyn), cell 12 (shrink, tau), cell 10 (VAR, grid, lp, px), cell 1. TRAIN only.
# =================================================================================================
from scipy.stats import norm

LAMS = [1.0, 0.999, 0.995, 0.99]
QS = [0.50, 0.65, 0.75, 0.90]
WINDOW = "z7"


def bayes_filter(x, r, H, lam):
    """Recursive Bayesian linear regression with forgetting. Returns per-bar yhat, v, and ready.

    At bar t only observations with index <= t-H are folded in, so every r used is fully realised.
    """
    n = len(x)
    m = np.zeros(2)
    P = np.eye(2) * 1e6                     # diffuse prior: no edge, no confidence in that
    s2 = np.nan
    yhat = np.full(n, np.nan)
    vv = np.full(n, np.nan)
    nobs = np.zeros(n)
    cnt = 0
    for t in range(n):
        j = t - H                            # this observation's forward window has closed
        if j >= 0 and np.isfinite(x[j]) and np.isfinite(r[j]):
            z = np.array([1.0, x[j]])
            Pm = P / lam
            if not np.isfinite(s2):
                s2 = r[j] ** 2 + 1.0
            S = float(z @ Pm @ z) + s2
            K = (Pm @ z) / S
            resid = r[j] - float(z @ m)
            m = m + K * resid
            P = (np.eye(2) - np.outer(K, z)) @ Pm
            s2 = lam * s2 + (1 - lam) * resid ** 2 if lam < 1 else \
                (s2 * cnt + resid ** 2) / (cnt + 1)
            cnt += 1
        if cnt >= 200 and np.isfinite(x[t]):
            zt = np.array([1.0, x[t]])
            yhat[t] = float(zt @ m)
            vv[t] = max(float(zt @ P @ zt), 1e-12)
        nobs[t] = cnt
    return yhat, vv, nobs


def run_bayes(H, lam, q):
    x = VAR["retail_ls"][WINDOW].values
    xl = pd.Series(x, index=grid).shift(1).values          # lag 1h, as everywhere else
    fwd = (lp.shift(-H) - lp).values * 1e4
    yhat, vv, nobs = bayes_filter(xl, fwd, H, lam)

    ok = np.isfinite(yhat) & np.isfinite(fwd) & (nobs >= 200)
    idx_all = np.where(ok)[0]
    idx_all = idx_all[idx_all % H == 0]
    if len(idx_all) < 40:
        return None
    cst_all, _spr, _xe = cost_dyn(idx_all, H, "ftmo_shape")

    y, sv = yhat[idx_all], np.sqrt(vv[idx_all])
    zq = norm.ppf(q)
    long_ok = (y - cst_all) / sv > zq
    short_ok = (-y - cst_all) / sv > zq
    side = np.where(long_ok, 1.0, np.where(short_ok, -1.0, 0.0))
    take = side != 0
    if take.sum() < 40:
        return None

    idx, sd = idx_all[take], side[take]
    cst, _s, _x = cost_dyn(idx, H, "ftmo_shape")
    gr = sd * fwd[idx]
    net = gr - cst
    se = gr.std(ddof=1) / np.sqrt(len(gr))
    mu, sdv, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)
    yr = grid[idx].year
    per = {}
    for yv in [2020, 2021, 2022, 2023]:
        msk = np.asarray(yr == yv)
        per[yv] = net[msk].mean() if msk.sum() >= 40 else np.nan
    return {"n": len(idx), "sel": 100 * take.mean(), "gross": gr.mean(), "cost": cst.mean(),
            "net": net.mean(), "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "shrunk": mu[0], "p_pos": p[0], "med_sd": float(np.median(sv)), **per}


# =================================================================================================
print("=" * 126)
print("BAYESIAN INFERENCE — lambda = memory, q = required confidence.  lambda=1, q=0.50 IS rule B.")
print("=" * 126)
print(f"{'H':>4}{'lambda':>9}{'q':>7}{'memory':>10}{'n':>7}{'sel%':>7}{'gross':>9}{'cost':>8}"
      f"{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>8}"
      f"{'2020':>9}{'2021':>9}{'2022':>9}{'2023':>9}")
rows = []
for H in [6, 12]:
    for lam in LAMS:
        mem = "inf" if lam >= 1 else f"~{1/(1-lam):.0f}"
        for q in QS:
            r = run_bayes(H, lam, q)
            if r is None:
                print(f"{H:>4}{lam:>9.3f}{q:>7.2f}{mem:>10}{'too few trades':>40}")
                continue
            rows.append({"H": H, "lam": lam, "q": q, **r})
            print(f"{H:>4}{lam:>9.3f}{q:>7.2f}{mem:>10}{r['n']:>7}{r['sel']:>6.1f}%"
                  f"{r['gross']:>9.2f}{r['cost']:>8.2f}{r['net']:>9.2f}{r['net_t']:>7.2f}"
                  f"{r['shrunk']:>9.2f}{100*r['p_pos']:>7.1f}%"
                  + "".join(f"{r[y]:>9.1f}" if np.isfinite(r[y]) else f"{'-':>9}"
                            for y in [2020, 2021, 2022, 2023]))
        print()
B20 = pd.DataFrame(rows)

# =================================================================================================
# DID IT BEAT ITS OWN CORNER?
# =================================================================================================
print("=" * 126)
print("THE ONLY COMPARISON THAT MATTERS — everything vs the lambda=1, q=0.50 corner (= rule B)")
print("=" * 126)
for H in [6, 12]:
    g = B20[B20.H == H]
    if not len(g):
        continue
    corner = g[(g.lam == 1.0) & (g.q == 0.50)]
    if not len(corner):
        continue
    c = corner.iloc[0]
    print(f"\n  H={H}h   corner: net {c.net:+.2f}  shrunk {c.shrunk:+.2f}  p {100*c.p_pos:.1f}%  "
          f"2022 {c[2022]:+.1f}")
    better = g[(g.shrunk > c.shrunk) & ~((g.lam == 1.0) & (g.q == 0.50))]
    y22 = g[(g[2022] > c[2022]) & ~((g.lam == 1.0) & (g.q == 0.50))]
    print(f"    cells beating the corner on shrunk edge ... {len(better)} of {len(g)-1}")
    print(f"    cells beating the corner on 2022 .......... {len(y22)} of {len(g)-1}")
    # the real bar: 2022 up AND no other year down
    strict = []
    for _, r in g.iterrows():
        if r.lam == 1.0 and r.q == 0.50:
            continue
        if not np.isfinite(r[2022]) or r[2022] <= c[2022]:
            continue
        others = [y for y in [2020, 2021, 2023]
                  if np.isfinite(r[y]) and np.isfinite(c[y]) and r[y] < c[y] - 1e-9]
        if not others:
            strict.append(r)
    print(f"    2022 UP and no other year DOWN ............ {len(strict)}  <- the pre-committed bar")
    if strict:
        S = pd.DataFrame(strict)
        print(S[["lam", "q", "n", "sel", "net", "net_t", "shrunk", "p_pos",
                 2020, 2021, 2022, 2023]].round(2).to_string(index=False))

# =================================================================================================
# VERDICT
# =================================================================================================
allstrict = []
for H in [6, 12]:
    g = B20[B20.H == H]
    corner = g[(g.lam == 1.0) & (g.q == 0.50)]
    if not len(g) or not len(corner):
        continue
    c = corner.iloc[0]
    for _, r in g.iterrows():
        if r.lam == 1.0 and r.q == 0.50:
            continue
        if np.isfinite(r[2022]) and r[2022] > c[2022] and not [
                y for y in [2020, 2021, 2023]
                if np.isfinite(r[y]) and np.isfinite(c[y]) and r[y] < c[y] - 1e-9]:
            allstrict.append({"H": H, **r.to_dict()})
print("\n" + "=" * 126)
print("--- pre-committed decision rule ---")
print(f"  cells where 2022 improves AND no other year worsens : {len(allstrict)} of {len(B20)-2}")
best = B20.loc[B20.shrunk.idxmax()]
print(f"  best shrunk overall : H={best.H}h lambda={best.lam} q={best.q} -> "
      f"{best.shrunk:+.2f} bp, p {100*best.p_pos:.1f}%, n {best.n:.0f}, trades {best.sel:.0f}% of bars")
verdict = ("INFERENCE ADDS SOMETHING" if len(allstrict) else
           "NOTHING BEATS THE CORNER — rule B stands, the machinery bought nothing")
print(f"  VERDICT: {verdict}")
print("=" * 126)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

g12 = B20[B20.H == 12]
for i, lam in enumerate(LAMS):
    s = g12[g12.lam == lam].sort_values("q")
    if len(s):
        ax[0].plot(s.q, s.shrunk, marker="o", ms=5, lw=2, color=PAL[i % len(PAL)],
                   label=f"lambda={lam} (mem {'inf' if lam>=1 else f'~{1/(1-lam):.0f}'})")
c12 = g12[(g12.lam == 1.0) & (g12.q == 0.50)]
if len(c12):
    ax[0].scatter([0.50], [c12.iloc[0].shrunk], s=140, facecolors="none",
                  edgecolors=PAL[5], lw=2, zorder=5, label="rule B corner")
ax[0].set_xlabel("q — confidence required before trading")
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("H=12h — does carrying a belief beat refitting?\ncircled point IS rule B")
ax[0].legend(frameon=False, fontsize=8)

yrs = [2020, 2021, 2022, 2023]
sub = g12[g12.q == 0.75].sort_values("lam")
w_ = 0.2
xx = np.arange(len(yrs))
for i, (_, r) in enumerate(sub.iterrows()):
    ax[1].bar(xx + (i - len(sub) / 2) * w_, [r[y] for y in yrs], width=w_,
              color=PAL[i % len(PAL)], label=f"lambda={r.lam}")
ax[1].axhline(0, color="#0b0b0b", lw=1.2)
ax[1].set_xticks(xx)
ax[1].set_xticklabels(yrs)
ax[1].set_ylabel("net bp/trade")
ax[1].set_title("Per-year at q=0.75 — does forgetting rescue 2022?\nshorter memory = darker")
ax[1].legend(frameon=False, fontsize=8, ncol=4)

fig.tight_layout()
cellplot(fig, 20, "bayesian_inference")
