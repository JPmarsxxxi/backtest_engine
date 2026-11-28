# =================================================================================================
# x099 CELL 17 — RISK OF RUIN WITH AN UNCERTAIN EDGE.   Chen & Ankenman ch23, pp.288-296.
#
# Cell 16 used ONE number for the edge. Ch23 exists because that is not good enough:
#
#     mu = 0    -> R(200) = 100%
#     mu = 0.8  -> R(200) = 10.84%
#     mu = 1    -> R(200) = 6.22%
#     mu = 2    -> R(200) = 0.387%
#     "So this is a nearly 100% range of RoR values, ALL WITHIN ONE STANDARD DEVIATION of the
#      population mean."                                                   (23_chapter_23.txt:41)
#
# The fix: stop picking a number, integrate the ruin function over the whole distribution of what
# the edge might be.
#     "we can make a normal distribution curve around w... At each w, we can use the risk of ruin
#      function we've calculated all along... multiply all the risk of ruin values by the
#      probability that the value is our true win rate and sum it all up"
#
# THREE VERSIONS, worst-to-best epistemics:
#   1 NAIVE      R at the raw measured edge. What cell 16 would have done without cell 12.
#   2 CH23       integrate over N(measured, se) — the book's own method.
#   3 OURS       integrate over cell 12's BAYESIAN POSTERIOR. The book explicitly flags this as the
#                better move it is not making:
#                "this method doesn't incorporate information about the underlying distribution.
#                 This is particularly true where the observed mean is very high, when Bayesian
#                 analysis would dampen the observation relative to the population's win rate
#                 distribution."                                          (23_chapter_23.txt:78)
#                We already built that dampening in cell 12, so we can do the version they skipped.
#
# THE FLOOR, and this is the whole cell in one line. R = 1 whenever mu <= 0 ("Risk of ruin is 100%
# for games with negative expectation"). So any probability mass at or below zero passes straight
# through the integral:
#
#     RoR  >=  p(true edge <= 0)          -- NO position size can get under this
#
# Cell 12 put p(edge>0) at 86-98% for these rules. That alone floors ruin at 2-14% before variance
# is considered at all.
#
# NO NEW TRIALS. Same 12 rules, priced under uncertainty. Running total stays 1,014.
# Reuses cell 16 (inp, ror, realised, DD_TOTAL, DD_DAILY, TARGET), cell 12 (shrink, tau),
# cell 1 (cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import norm

NG = 1201                      # grid points for the integral


def ror_integrated(mu_c, sd_c, sig_bp, f, b=DD_TOTAL):
    """E[R] over a normal belief N(mu_c, sd_c) about the true per-trade edge, in bp.
    R(mu) = 1 for mu <= 0 by ch22, so the mass at or below zero passes through untouched."""
    lo, hi = mu_c - 6 * sd_c, mu_c + 6 * sd_c
    g = np.linspace(lo, hi, NG)
    w = norm.pdf(g, mu_c, sd_c)
    w /= w.sum()
    R = np.where(g <= 0, 1.0, np.exp(-2.0 * b * np.maximum(g, 1e-12) * 1e4 / (f * sig_bp ** 2)))
    return float((w * R).sum()), float(w[g <= 0].sum())


# mean cost per rule — cell 16's `inp` did not carry it; cell 15's `store` does
COST_OF = {k: cst.mean() for k, (idx, sd, fw, cst) in store.items()}

# --- the three beliefs, per rule --------------------------------------------------------------------
print("=" * 122)
print("THE THREE BELIEFS ABOUT OUR EDGE  (bp per trade)")
print("=" * 122)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'raw mu':>9}{'se':>8}"
      f"{'posterior mu':>14}{'posterior sd':>14}{'p(edge<=0)':>13}{'-> RoR FLOOR':>14}")
BEL = {}
for k, d in inp.items():
    se = d["sig"] / np.sqrt(d["n"])
    mu_p, sd_p, p_pos = shrink(np.array([d["mu"]]), np.array([se]),
                               np.array([COST_OF[k]]), tau)
    mu_p, sd_p, p_pos = float(mu_p[0]), float(sd_p[0]), float(p_pos[0])
    floor = 1.0 - p_pos
    BEL[k] = {"se": se, "mu_p": mu_p, "sd_p": sd_p, "floor": floor}
    print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{d['mu']:>9.2f}{se:>8.2f}{mu_p:>14.2f}{sd_p:>14.2f}"
          f"{100*floor:>12.1f}%{100*floor:>13.1f}%")
print("\n  The last two columns are the same number. That is the point: mass at or below zero")
print("  is ruin with certainty, so it survives the integral untouched and floors the answer.")

# --- the three versions, at the sizes that matter ------------------------------------------------------
print("\n" + "=" * 122)
print("HOW MUCH DOES THE UNCERTAINTY COST?   (z7 12h — the cell that passed every earlier gate)")
print("=" * 122)
for k in [("z7", 12, "A"), ("z7", 12, "B"), ("z7", 12, "C")]:
    d, bl = inp[k], BEL[k]
    print(f"\n  {k[0]} {k[1]}h rule {k[2]}   sigma {d['sig']:.1f} bp   {d['tpy']:.0f} trades/yr")
    print(f"{'size f':>9}{'ann ret':>10}{'1 NAIVE':>11}{'2 CH23':>11}{'3 OURS':>11}{'floor':>9}")
    for f in [0.05, 0.10, 0.15, 0.20, 0.35, 0.50]:
        naive = ror(d["mu"], d["sig"], f)
        ch23, _ = ror_integrated(d["mu"], bl["se"], d["sig"], f)
        ours, fl = ror_integrated(bl["mu_p"], bl["sd_p"], d["sig"], f)
        ann = d["tpy"] * f * bl["mu_p"] / 1e4
        print(f"{f:>9.2f}{100*ann:>9.1f}%{100*naive:>10.2f}%{100*ch23:>10.2f}%"
              f"{100*ours:>10.2f}%{100*fl:>8.1f}%")

# --- the fundable window, redone under uncertainty ---------------------------------------------------------
print("\n" + "=" * 122)
print("THE FUNDABLE WINDOW UNDER UNCERTAINTY   (needs RoR<=5%, return>=10%/yr, maxDD<=10%, 0 breaches)")
print("=" * 122)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'floor':>9}{'f min (10%/yr)':>16}"
      f"{'f max (naive)':>15}{'f max (ch23)':>14}{'f max (ours)':>14}{'window':>10}")
FG = np.linspace(0.01, 2.0, 200)
rows = []
for k, d in inp.items():
    bl = BEL[k]
    lo = next((f for f in FG if d["tpy"] * f * bl["mu_p"] / 1e4 >= TARGET), np.nan)
    hi_n = max([f for f in FG if ror(bl["mu_p"], d["sig"], f) <= 0.05], default=np.nan)
    hi_c = max([f for f in FG if ror_integrated(d["mu"], bl["se"], d["sig"], f)[0] <= 0.05],
               default=np.nan)
    hi_o = max([f for f in FG if ror_integrated(bl["mu_p"], bl["sd_p"], d["sig"], f)[0] <= 0.05],
               default=np.nan)
    good = np.isfinite(lo) and np.isfinite(hi_o) and lo <= hi_o
    rows.append({"window": k[0], "H": k[1], "rule": k[2], "floor": bl["floor"],
                 "f_lo": lo, "f_hi_ours": hi_o, "ok": good})
    print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{100*bl['floor']:>8.1f}%{lo:>16.3f}"
          f"{hi_n:>15.3f}{hi_c:>14.3f}{hi_o:>14.3f}"
          f"{('[%.2f,%.2f]' % (lo, hi_o)) if good else 'EMPTY':>10}")
FU2 = pd.DataFrame(rows)

# --- what tolerance WOULD it take? ----------------------------------------------------------------------------
print("\n" + "=" * 122)
print("INVERTING THE QUESTION — what ruin tolerance buys FTMO's 10%/yr?")
print("=" * 122)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'f for 10%/yr':>15}{'RoR there (ours)':>19}"
      f"{'floor':>9}{'reading':>26}")
for k, d in inp.items():
    bl = BEL[k]
    lo = next((f for f in FG if d["tpy"] * f * bl["mu_p"] / 1e4 >= TARGET), np.nan)
    if not np.isfinite(lo):
        print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{'unreachable':>15}")
        continue
    R, fl = ror_integrated(bl["mu_p"], bl["sd_p"], d["sig"], lo)
    read = ("coin flip or worse" if R > 0.5 else "heavy gamble" if R > 0.25
            else "material risk" if R > 0.10 else "tolerable")
    print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{lo:>15.3f}{100*R:>18.1f}%{100*fl:>8.1f}%{read:>26}")

# --- the withdrawal trap, which applies regardless ---------------------------------------------------------------
print("\n" + "=" * 122)
print("AND IT IS WORSE THAN ANY NUMBER ABOVE (ch22 key concept):")
print("  'Maintaining a bankroll at a given level will not provide insulation from risk of ruin;")
print("   if we have a bankroll N and we take all the money above N out of the bankroll on a")
print("   regular basis, our risk of ruin is 100%.'")
print("  FTMO pays profit out and resets the balance. Every figure above assumes the account is")
print("  allowed to COMPOUND. Under a payout-and-reset policy the correct answer is 100%.")

# --- verdict ---------------------------------------------------------------------------------------------------
print("\n" + "=" * 122)
print("--- pre-committed decision rule ---")
print(f"  rules with a non-empty fundable window under UNCERTAINTY: {int(FU2.ok.sum())} of {len(FU2)}")
print(f"  lowest achievable RoR for ANY rule at ANY size (the floor) . {100*FU2.floor.min():.1f}%")
verdict = "FUNDABLE UNDER UNCERTAINTY" if FU2.ok.any() else "NOT FUNDABLE — uncertainty closes the window further"
print(f"  VERDICT: {verdict}")
print("=" * 122)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

k = ("z7", 12, "B")
d, bl = inp[k], BEL[k]
ff = np.linspace(0.02, 1.0, 120)
ax[0].plot(ff, [100 * ror(d["mu"], d["sig"], f) for f in ff], lw=2, color=GRAY,
           label="1 naive — one number, measured")
ax[0].plot(ff, [100 * ror_integrated(d["mu"], bl["se"], d["sig"], f)[0] for f in ff], lw=2,
           color=PAL[2], label="2 ch23 — integrate over the standard error")
ax[0].plot(ff, [100 * ror_integrated(bl["mu_p"], bl["sd_p"], d["sig"], f)[0] for f in ff], lw=2.4,
           color=PAL[0], label="3 ours — integrate over the Bayesian posterior")
ax[0].axhline(100 * bl["floor"], color=PAL[5], ls="--", lw=1.6,
              label=f"floor = p(edge<=0) = {100*bl['floor']:.1f}%")
ax[0].axhline(5, color="#0b0b0b", ls=":", lw=1.2)
ax[0].set_xlabel("position size f")
ax[0].set_ylabel("risk of ruin, %")
ax[0].set_title(f"{k[0]} {k[1]}h rule {k[2]} — what honesty costs\nno size gets under the dashed floor")
ax[0].legend(frameon=False, fontsize=8)

g = np.linspace(bl["mu_p"] - 4 * bl["sd_p"], bl["mu_p"] + 4 * bl["sd_p"], 400)
w = norm.pdf(g, bl["mu_p"], bl["sd_p"])
Rg = np.where(g <= 0, 1.0, np.exp(-2 * DD_TOTAL * np.maximum(g, 1e-12) * 1e4 / (0.15 * d["sig"] ** 2)))
ax2 = ax[1].twinx()
ax[1].fill_between(g, w / w.max(), color=PAL[0], alpha=.30, label="what we believe the edge is")
ax[1].fill_between(g[g <= 0], (w / w.max())[g <= 0], color=PAL[5], alpha=.55,
                   label=f"edge <= 0 : {100*bl['floor']:.1f}% -> certain ruin")
ax2.plot(g, 100 * Rg, color="#0b0b0b", lw=2, label="risk of ruin at f=0.15")
ax[1].axvline(0, color="#0b0b0b", lw=1.2)
ax[1].set_xlabel("true edge, bp per trade")
ax[1].set_ylabel("belief (scaled)")
ax2.set_ylabel("risk of ruin at that edge, %")
ax[1].set_title("Ch23 — the ruin curve weighted by belief\nthe red mass is ruin at 100%, whatever we size at")
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax2.legend(frameon=False, fontsize=8, loc="upper right")

fig.tight_layout()
cellplot(fig, 17, "ruin_under_uncertainty")
