# =================================================================================================
# x099 CELL 12 — CELL 8's SHRINKAGE, applied to the crowd signal.   Chen & Ankenman ch3, pp.42-44.
#
# Cell 10 put 45 combos through three gates; 3 signal combos survived (retail_ls z7/6h, d1/12h,
# d1/24h) plus 4 controls that cell 11 showed are the SAME SERIES (rho 0.97, same position 99.8% of
# bars). Cell 11 also showed the money is not beta: the BETA term is under 0.5 bp everywhere.
#
# So: one real-looking effect, best cell +64.21 bp/trade net of cost, t 3.84.
# The book's answer to a number that good is not to celebrate it.
#
#     Observed +1.15 BB/100 over 16,900 hands -> classical MLE +1.15 -> posterior mode -1 BB/100.
#     "Nearly as likely to be a losing player who has gotten lucky as he is to have a positive rate."
#
# THE PRIOR IS ESTIMATED FROM THE WHOLE SEARCH, NOT THE WINNERS. That is the entire point. We ran
# trade() on 3 survivors; here we run it on ALL 45 combos, because the spread of the full population
# is what says how big a real edge in this family plausibly is. Winners-only would beg the question.
#   prior on true GROSS edge : N(0, tau^2)     (zero-sum before costs; cell 11 confirmed beta ~ 0)
#   prior on true NET edge   : N(-cost, tau^2) (the rake argument, ch3 p.42)
#   tau^2 = var(gross across all 45) - mean(se^2)
#
# ALSO CLOSES THE CELL 8 DEFECT I flagged: its convergence table solved for the posterior MEAN
# crossing zero (the p>50% bar) while the verdict used p>90%. Here n is solved for p>90% directly.
#
# EFFECTIVE TRIALS: 45 combos is not 45 independent looks. retail_ls and toptrader_count_ls are one
# series; windows (lvl/z7/d1) and horizons (6/12/24) are nested. Reported, not hidden.
#
# Reuses cell 10 (trade, VAR, WINS, HRS, OPP, ROLE, G3) and cell 1 (cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import norm

# --- run the FULL search, not just the winners ------------------------------------------------------
allr = []
for c in OPP:
    for w in WINS:
        for H in HRS:
            r = trade(VAR[c][w].values, H)
            if r is None:
                continue
            r.pop("series", None)
            allr.append({"feature": c, "role": ROLE[c], "window": w, "H": H, **r})
A = pd.DataFrame(allr)
A["se"] = np.abs(A.gross / A.gross_t)

tau = np.sqrt(max(A.gross.var(ddof=1) - (A.se ** 2).mean(), 0.0))
print("=" * 112)
print("THE PRIOR, built from the whole search")
print("=" * 112)
print(f"  combos traded ............. {len(A)} of 45")
print(f"  observed GROSS edge ....... mean {A.gross.mean():+.2f}  sd {A.gross.std(ddof=1):.2f} bp")
print(f"  mean se ................... {A.se.mean():.2f} bp")
print(f"  EMPIRICAL tau ............. sqrt({A.gross.var(ddof=1):.1f} - {(A.se**2).mean():.1f}) = {tau:.2f} bp")
print(f"  mean cost ................. {A.cost.mean():.2f} bp")
print("  (prior mean on gross is 0: zero-sum before costs, and cell 11 measured beta ~ 0.)")
print(f"  NOTE the observed gross mean is {A.gross.mean():+.2f}, not 0 — a family-wide tilt this")
print("       prior deliberately refuses to credit. That makes the shrinkage conservative.")

# --- effective trials --------------------------------------------------------------------------------
fam = {"retail_ls": "count-ratio", "toptrader_count_ls": "count-ratio", "toptrader_ls": "size-ratio",
       "taker_ls": "taker-flow", "funding": "funding"}
print(f"\n  nominal trials ............ {len(A)}")
print(f"  distinct data series ...... {len(set(fam.values()))} "
      f"(retail & toptrader-count are one series, cell 11 rho 0.97)")
print(f"  windows x horizons ........ {len(WINS)} x {len(HRS)}, nested and overlapping")

# --- shrink -------------------------------------------------------------------------------------------
def shrink(net, se, cost, t):
    lp, pp = 1.0 / se ** 2, 1.0 / t ** 2
    mu = (net * lp + (-cost) * pp) / (lp + pp)
    sd = 1.0 / np.sqrt(lp + pp)
    return mu, sd, 1.0 - norm.cdf(0.0, mu, sd)


A["shrunk"], A["shrunk_sd"], A["p_pos"] = shrink(A.net.values, A.se.values, A.cost.values, tau)

W = A[A.feature.isin(["retail_ls", "toptrader_count_ls"])].copy()
W = W.reindex(W.net.sort_values(ascending=False).index)
print("\n" + "=" * 112)
print("THE COUNT-RATIO FAMILY, before and after")
print("=" * 112)
print(f"{'feature':>20}{'role':>9}{'win':>5}{'H':>4}{'n':>6}{'net':>9}{'se':>7}{'t':>7}"
      f"{'shrunk':>9}{'p(>0)':>8}{'verdict':>12}")
for _, r in W.iterrows():
    v = "SURVIVES" if r.p_pos > 0.90 else ("ambiguous" if r.p_pos > 0.50 else "dies")
    print(f"{r.feature:>20}{r.role:>9}{r.window:>5}{r.H:>4}{r.n:>6}{r.net:>9.2f}{r.se:>7.2f}"
          f"{r.net/r.se:>7.2f}{r.shrunk:>9.2f}{100*r.p_pos:>7.1f}%{v:>12}")

ib = int(A.net.idxmax())
b = A.loc[ib]
print(f"\n  best of all {len(A)}: {b.feature} {b.window} {b.H}h — classical {b.net:+.2f} bp, "
      f"shrunk {b.shrunk:+.2f} bp, p(>0) {100*b.p_pos:.1f}%")

# --- the book's table ------------------------------------------------------------------------------------
print("\n" + "=" * 112)
print(f"THE BOOK'S TABLE (ch3 p.43) for the best cell, prior N(-{b.cost:.1f}, {tau:.1f})")
print("=" * 112)
gr = np.arange(-60, 121, 20.0)
pri = norm.pdf(gr, -b.cost, tau); pri /= pri.sum()
lik = norm.pdf(b.net, gr, b.se)
pos = pri * lik; pos /= pos.sum()
print(f"{'true net edge bp':>18}{'prior p(B)':>13}{'lik p(A|B)':>13}{'posterior':>12}")
for x, p1, l1, p2 in zip(gr, pri, lik, pos):
    print(f"{x:>18.0f}{100*p1:>12.2f}%{l1:>13.6f}{100*p2:>11.2f}%")
print(f"  classical MLE {b.net:+.2f} bp   posterior mode {gr[np.argmax(pos)]:+.0f} bp   "
      f"posterior mean {(gr*pos).sum():+.2f} bp")

# --- sensitivity ------------------------------------------------------------------------------------------
print("\n" + "=" * 112)
print("SENSITIVITY — how much does the answer depend on the prior width?")
print("=" * 112)
TAUS = sorted(set([5.0, 10.0, 20.0, 40.0, round(float(tau), 2)]))
print(f"{'tau bp':>9}{'best shrunk':>14}{'best p(>0)':>13}{'#p>50%':>9}{'#p>90%':>9}")
for t in TAUS:
    mu, sd, p = shrink(A.net.values, A.se.values, A.cost.values, t)
    lab = f"{t:.2f}" + ("*" if abs(t - tau) < 1e-6 else "")
    print(f"{lab:>9}{mu[ib]:>14.2f}{100*p[ib]:>12.1f}%{(p>.5).sum():>9}{(p>.9).sum():>9}")
print("  * = empirical prior")

# --- convergence, solved for p>90% (the cell 8 defect, fixed) ------------------------------------------------
print("\n" + "=" * 112)
print("CONVERGENCE — trades needed for p(edge>0) > 90%   [cell 8 solved this for p>50%; this is the right bar]")
print("=" * 112)
Z90 = norm.ppf(0.90)


def n_for_90(net, se0, n0, cost, t):
    if net <= 0:
        return np.nan
    for mult in np.geomspace(0.05, 5e4, 900):
        n = n0 * mult
        se = se0 * np.sqrt(n0 / n)
        lp, pp = 1 / se ** 2, 1 / t ** 2
        mu, sd = (net * lp - cost * pp) / (lp + pp), 1 / np.sqrt(lp + pp)
        if mu / sd >= Z90:
            return n
    return np.nan


print(f"{'tau bp':>9}{'n for p>90%':>15}{'x current n':>14}{'years @ 24h':>14}{'status now':>14}")
for t in TAUS:
    nn = n_for_90(b.net, b.se, b.n, b.cost, t)
    mu, sd, p = shrink(np.array([b.net]), np.array([b.se]), np.array([b.cost]), t)
    lab = f"{t:.2f}" + ("*" if abs(t - tau) < 1e-6 else "")
    if np.isfinite(nn):
        print(f"{lab:>9}{nn:>15,.0f}{nn/b.n:>13.1f}x{nn*b.H/24/365:>14,.1f}"
              f"{('ALREADY THERE' if nn <= b.n else 'not yet'):>14}")
    else:
        print(f"{lab:>9}{'unreachable':>15}")

# --- verdict ---------------------------------------------------------------------------------------------------
verdict = ("SURVIVES SHRINKAGE" if b.p_pos > 0.90 else
           "AMBIGUOUS" if b.p_pos > 0.50 else "SHRINKS TO NOTHING")
print("\n" + "=" * 112)
print("--- pre-committed decision rule (empirical prior) ---")
print(f"  best cell p(true net edge > 0) ..... {100*b.p_pos:.1f}%   (survives >90%, dies <50%)")
print(f"  combos with p > 90% ................ {(A.p_pos>.9).sum()} of {len(A)}")
print(f"  combos with p > 50% ................ {(A.p_pos>.5).sum()} of {len(A)}")
print(f"  VERDICT: {verdict}")
print("=" * 112)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))

col = [PAL[0] if r == "count-ratio" else GRAY for r in A.feature.map(fam)]
ax[0].scatter(A.net, A.shrunk, s=34, alpha=.85, c=col)
ax[0].scatter(b.net, b.shrunk, s=110, facecolors="none", edgecolors=PAL[5], lw=1.8, label="best cell")
lim = [min(A.net.min(), A.shrunk.min()) - 5, max(A.net.max(), A.shrunk.max()) + 5]
ax[0].plot(lim, lim, color=GRAY, ls="--", lw=1.4, label="no shrinkage")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].axvline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xlabel("measured net edge, bp/trade")
ax[0].set_ylabel("what to actually believe, bp/trade")
ax[0].set_title(f"Shrinkage, prior N(-cost, {tau:.1f})\nblue = the count-ratio family")
ax[0].legend(frameon=False, fontsize=9)

tg = np.linspace(2, 60, 150)
pb = [shrink(np.array([b.net]), np.array([b.se]), np.array([b.cost]), t)[2][0] for t in tg]
ax[1].plot(tg, 100 * np.array(pb), color=PAL[0], lw=2, label="best cell, p(edge>0)")
ax[1].axhline(90, color=GRAY, ls="--", lw=1.4)
ax[1].axhline(50, color=GRAY, ls=":", lw=1.4)
ax[1].axvline(tau, color=PAL[5], lw=1.6, label=f"empirical tau = {tau:.1f}")
ax[1].set_xlabel("prior width tau, bp")
ax[1].set_ylabel("p(true net edge > 0), %")
ax[1].set_title(f"Does the verdict depend on the prior?\n{verdict.lower()} at the empirical tau")
ax[1].legend(frameon=False, fontsize=9, loc="lower right")

fig.tight_layout()
cellplot(fig, 12, "crowd_shrinkage")
