# =================================================================================================
# x099 CELL 8 — BAYESIAN SHRINKAGE of cell 7's 96 brackets.   Chen & Ankenman ch3, pp.42-44.
#
# Book: player observed +1.15 BB/100 over 16,900 hands. Classical MLE = +1.15. Impose a prior over
# true win rates centred on -rake and the posterior mode is -1 BB/100. "Nearly as likely to be a
# losing player who got lucky."
#
# Translation, exact not metaphorical:
#   rake  ->  cost. Trading is zero-sum GROSS; spread+commission+swap is the net outflow.
#             So prior on true NET edge is centred at -cost, i.e. prior on true GROSS edge is N(0, tau^2).
#   hands ->  n trades. se shrinks as 1/sqrt(n), so more data earns belief (book: n=100k flips it).
#
# Bonus: this IS the multiple-testing correction. "Best of 96 at +5.18" and "5 BB/100 players don't
# exist" are the same statement. No Bonferroni needed - the prior does it.
#
# NO NEW TRIALS. Re-analysis of the same 96 cells; selection cardinality unchanged.
# Needs from cell 7: R. From cell 1: cellplot, PAL, GRAY.  TRAIN only.
# =================================================================================================
from scipy.stats import norm

g, gt, cst, net = R.gross.values, R.gross_t.values, R.cost.values, R.net.values
nobs = R.n.values.astype(float)
se = np.abs(g / gt)                       # se(net) == se(gross); cost is deterministic

# --- empirical prior width -----------------------------------------------------------------------
# net_i ~ N(theta_i, se_i^2),  theta_i ~ N(-cost_i, tau^2)   =>   gross_i ~ N(0, tau^2 + se_i^2)
tau_emp = np.sqrt(max(g.var(ddof=1) - (se ** 2).mean(), 0.0))


def shrink(tau):
    lp, pp = 1.0 / se ** 2, 1.0 / tau ** 2
    mu = (net * lp + (-cst) * pp) / (lp + pp)
    sd = 1.0 / np.sqrt(lp + pp)
    return mu, sd, 1.0 - norm.cdf(0.0, mu, sd)


TAUS = [1.0, 2.0, 3.0, 5.0, 8.0, tau_emp]
ib = int(np.argmax(net / se))   # best bracket by t on net

print("=" * 104)
print("SETUP")
print("=" * 104)
print(f"  brackets .................. {len(R)}")
print(f"  observed GROSS edge ....... mean {g.mean():+.2f}  sd {g.std(ddof=1):.2f} bp")
print(f"  mean se ................... {se.mean():.2f} bp")
print(f"  EMPIRICAL prior width tau . sqrt({g.var(ddof=1):.2f} - {(se**2).mean():.2f}) = {tau_emp:.2f} bp")
print(f"    (caveat: the 96 grids overlap heavily, so this tau is noisy, not biased)")
print(f"  best bracket .............. {R.deadline[ib]}/{R['dir'][ib]} tgt {R.target[ib]:.0f} stop {R.stop[ib]:.0f}"
      f"   net {net[ib]:+.2f} bp  se {se[ib]:.2f}  t {net[ib]/se[ib]:+.2f}  cost {cst[ib]:.2f}  n {nobs[ib]:.0f}")

# --- sensitivity ---------------------------------------------------------------------------------
print("\n" + "=" * 104)
print("SENSITIVITY — the verdict as a function of how wide we let the prior be")
print("=" * 104)
print(f"{'tau bp':>8}{'best: shrunk':>14}{'best: p(>0)':>13}{'#p>50%':>9}{'#p>90%':>9}{'mean shrunk':>13}")
rowsS = []
for t in TAUS:
    mu, sd, p = shrink(t)
    lab = f"{t:.2f}" + ("*" if abs(t - tau_emp) < 1e-9 else "")
    print(f"{lab:>8}{mu[ib]:>14.2f}{100*p[ib]:>12.1f}%{(p>.5).sum():>9}{(p>.9).sum():>9}{mu.mean():>13.2f}")
    rowsS.append((t, mu[ib], p[ib], (p > .5).sum(), (p > .9).sum()))
print("  * = empirical prior.   classical says the best bracket is "
      f"{net[ib]:+.2f} bp and {(net>0).sum()} of {len(R)} brackets are positive.")

# --- book-style discrete table for the best bracket -----------------------------------------------
print("\n" + "=" * 104)
print(f"THE BOOK'S TABLE (ch3 p.43) for the best bracket, prior tau = {tau_emp:.2f}")
print("=" * 104)
grid = np.arange(-30, 16, 5.0)
pri = norm.pdf(grid, -cst[ib], tau_emp); pri /= pri.sum()
lik = norm.pdf(net[ib], grid, se[ib])
pos = pri * lik; pos /= pos.sum()
print(f"{'true net edge bp':>18}{'prior p(B)':>13}{'lik p(A|B)':>13}{'posterior':>12}")
for x, a, b, c in zip(grid, pri, lik, pos):
    print(f"{x:>18.0f}{100*a:>12.2f}%{b:>13.5f}{100*c:>11.2f}%")
print(f"{'':>18}{'':>13}{'':>13}{'':>12}")
print(f"  classical MLE ... {net[ib]:+.2f} bp      posterior mode ... {grid[np.argmax(pos)]:+.0f} bp"
      f"      posterior mean ... {(grid*pos).sum():+.2f} bp")

# --- how much data would it take? -----------------------------------------------------------------
# posterior mean crosses 0 when  net/se^2 = cost/tau^2  ->  se^2 = net*tau^2/cost,  se^2 ~ 1/n
print("\n" + "=" * 104)
print("CONVERGENCE — trades needed before the prior stops dominating (book: n=16.9k -> -1, n=100k -> +1)")
print("=" * 104)
print(f"{'tau bp':>8}{'n needed (best)':>18}{'x current n':>13}{'BTC-years @ 48h':>18}")
for t in TAUS:
    if net[ib] <= 0:
        print(f"{t:>8.2f}{'never (net<=0)':>18}");  continue
    nreq = nobs[ib] * se[ib] ** 2 * cst[ib] / (net[ib] * t ** 2)
    print(f"{t:>8.2f}{nreq:>18,.0f}{nreq/nobs[ib]:>12.1f}x{nreq*48/24/365:>18,.1f}")

# --- verdict ---------------------------------------------------------------------------------------
mu_e, sd_e, p_e = shrink(tau_emp)
verdict = ("SURVIVES SHRINKAGE" if p_e[ib] > 0.90 else
           "AMBIGUOUS" if p_e[ib] > 0.50 else "SHRINKS TO NOTHING")
print("\n" + "=" * 104)
print("--- pre-committed decision rule (empirical prior) ---")
print(f"  best bracket p(true net edge > 0) ....... {100*p_e[ib]:.1f}%   (survives at >90%, dies at <50%)")
print(f"  brackets with p > 90% .................. {(p_e>.9).sum()} of {len(R)}")
print(f"  VERDICT: {verdict}")
print("=" * 104)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

ax[0].scatter(net, mu_e, s=26, alpha=.85, color=PAL[0])
ax[0].scatter(net[ib], mu_e[ib], s=90, facecolors="none", edgecolors=PAL[5], lw=1.8, label="best bracket")
lim = [min(net.min(), mu_e.min()) - 2, max(net.max(), mu_e.max()) + 2]
ax[0].plot(lim, lim, color=GRAY, ls="--", lw=1.4, label="no shrinkage")
ax[0].axhline(0, color="#0b0b0b", lw=1.0); ax[0].axvline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xlabel("measured net edge, bp")
ax[0].set_ylabel("what to actually believe, bp")
ax[0].set_title(f"Bayesian shrinkage, prior N(-cost, {tau_emp:.1f})\ndistance below the dashed line = the correction")
ax[0].legend(frameon=False, fontsize=9)

tg = np.linspace(0.5, 12, 120)
pb = [shrink(t)[2][ib] for t in tg]
nb_ = [(shrink(t)[2] > .9).sum() for t in tg]
ax[1].plot(tg, 100 * np.array(pb), color=PAL[0], lw=2, label="best bracket, p(edge>0)")
ax[1].axhline(50, color=GRAY, ls=":", lw=1.4); ax[1].axhline(90, color=GRAY, ls="--", lw=1.4)
ax[1].axvline(tau_emp, color=PAL[5], lw=1.6, label=f"empirical tau = {tau_emp:.2f}")
a2 = ax[1].twinx(); a2.plot(tg, nb_, color=GRAY, lw=1.4, ls="-.")
a2.set_ylabel("# of 96 brackets with p>90% (grey)")
ax[1].set_xlabel("prior width tau, bp  ->  how much we allow real edges to vary")
ax[1].set_ylabel("p(true net edge > 0), %")
ax[1].set_title(f"Does the answer depend on the prior?\n{verdict.lower()} at the empirical tau")
ax[1].legend(frameon=False, fontsize=9, loc="lower right")

fig.tight_layout()
cellplot(fig, 8, "bayesian_shrinkage")
