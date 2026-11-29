# =================================================================================================
# x099 CELL 16 — RISK OF RUIN at FTMO's real limits.   Chen & Ankenman ch22, pp.275-287.
#
# Fourteen cells asking "is there an edge" and not one asking "can we survive trading it". The book
# treats that as the more important half, and Part IV exists for it.
#
#     R(b) = e^(-2*mu*b/sigma^2)                                              (22.4)
#
# Their player: mu = 1 BB/hr, sigma = 12 BB/hr, bankroll 200 BB -> R = 6.22%. A GENUINE winner busts
# one time in sixteen, because the noise is 12x the edge.
#
# OUR RATIO IS THE SAME SHAPE. Per trade, z7 12h: edge ~25 bp raw (~11-13 shrunk), sd ~258 bp.
# sigma/mu ~ 10 raw, ~20 after shrinkage. We are that player, or worse.
#
# THE TWO KEY CONCEPTS THAT BITE US
#   "Risk of ruin is 100% for games with negative expectation."
#   "Maintaining a bankroll at a given level will not provide insulation from risk of ruin; if we
#    have a bankroll N and we take all the money above N out of the bankroll on a regular basis,
#    our risk of ruin is 100%."                                       <- this IS the FTMO payout model
#
# UNITS. Size at notional fraction f of the account. A trade returning r bp returns f*r/1e4 of the
# account, so mu_acct = f*mu/1e4 and sigma_acct = f*sigma/1e4, and 22.4 becomes
#     R = exp(-2*b*mu*1e4 / (f * sigma^2))          mu, sigma in bp;  b a fraction of the account
# f sits in the DENOMINATOR: halving size SQUARES the safety. That is R(a+b) = R(a)R(b) restated.
#
# WE USE THE SHRUNK EDGE, NOT THE MEASURED ONE. Cell 12's whole point. Using the raw +25 bp here
# would be the "initial success" error ch23 opens with.
#
# THE NORMAL FORMULA IS NOT TRUSTED ALONE. It understates fat tails, so every f is ALSO run through
# the realised trade sequence: compounded equity, true max drawdown, and actual daily-limit breaches
# counted rather than modelled.
#
# PRE-COMMITTED: a rule is FUNDABLE at some f if RoR <= 5% AND annual return >= 10% (FTMO's target)
# AND realised max drawdown <= 10% AND zero daily breaches.
#
# NO NEW TRIALS — same rules as cells 14-15, priced for survival. Running total stays 1,014.
# Reuses cell 15 (store, BB, M), cell 12 (shrink, tau), cell 1 (cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import norm

DD_TOTAL = 0.10          # FTMO max total drawdown, fraction of initial balance
DD_DAILY = 0.05          # FTMO max daily loss
TARGET = 0.10            # FTMO profit target
FS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.50]

print("=" * 118)
print("THE INPUTS — per trade, and how the book's player compares")
print("=" * 118)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'n':>7}{'trades/yr':>11}{'mu raw':>9}{'mu shrunk':>11}"
      f"{'sigma':>9}{'sigma/mu':>10}")
inp = {}
for (window, H, rule), (idx, sd, fw, cst) in store.items():
    net = sd * fw - cst
    span_yr = (grid[idx].max() - grid[idx].min()).days / 365.25
    tpy = len(net) / span_yr
    se = net.std(ddof=1) / np.sqrt(len(net))
    mu_s = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)[0][0]
    inp[(window, H, rule)] = {"net": net, "idx": idx, "mu": net.mean(), "mu_s": mu_s,
                              "sig": net.std(ddof=1), "tpy": tpy, "n": len(net)}
    print(f"{window:>5}{H:>4}{rule:>6}{len(net):>7}{tpy:>11.0f}{net.mean():>9.2f}{mu_s:>11.2f}"
          f"{net.std(ddof=1):>9.1f}{net.std(ddof=1)/max(mu_s,1e-9):>10.1f}")
print(f"\n  the book's player: mu 1, sigma 12, ratio 12.  Ours after shrinkage are in that region.")


def ror(mu_bp, sig_bp, f, b=DD_TOTAL):
    """Equation 22.4 in account units. Returns 1.0 for a non-positive edge, as the book requires."""
    if mu_bp <= 0:
        return 1.0
    return float(np.exp(-2.0 * b * mu_bp * 1e4 / (f * sig_bp ** 2)))


def realised(net_bp, idx, f):
    """Compound the ACTUAL trade sequence at size f. Returns realised max DD, worst day, breaches."""
    r = f * net_bp / 1e4
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = 1.0 - eq / peak
    floor_dd = 1.0 - eq.min()                       # vs INITIAL balance, FTMO's static rule
    day = pd.Series(r, index=grid[idx].normalize()).groupby(level=0).apply(lambda s: np.prod(1 + s) - 1)
    return {"maxdd_peak": dd.max(), "maxdd_initial": max(floor_dd, 0.0),
            "worst_day": day.min(), "daily_breaches": int((day < -DD_DAILY).sum()),
            "final": eq[-1] - 1.0, "eq": eq}


# =================================================================================================
# THE SIZING TABLE
# =================================================================================================
CANDS = [k for k in store if k[0] == "z7" and k[1] == 12] + [("d1", 12, "A")]
for k in CANDS:
    d = inp[k]
    print("\n" + "=" * 118)
    print(f"{k[0]} {k[1]}h rule {k[2]}   mu_shrunk {d['mu_s']:.2f} bp   sigma {d['sig']:.1f} bp   "
          f"{d['tpy']:.0f} trades/yr")
    print("=" * 118)
    print(f"{'size f':>8}{'RoR 22.4':>11}{'ann ret':>10}{'realised maxDD':>16}{'vs initial':>12}"
          f"{'worst day':>11}{'daily breaches':>16}{'FTMO':>8}")
    for f in FS:
        R = ror(d["mu_s"], d["sig"], f)
        ann = d["tpy"] * f * d["mu_s"] / 1e4
        rz = realised(d["net"], d["idx"], f)
        ok = (R <= 0.05 and ann >= TARGET and rz["maxdd_initial"] <= DD_TOTAL
              and rz["daily_breaches"] == 0)
        print(f"{f:>8.2f}{100*R:>10.2f}%{100*ann:>9.1f}%{100*rz['maxdd_peak']:>15.1f}%"
              f"{100*rz['maxdd_initial']:>11.1f}%{100*rz['worst_day']:>10.1f}%"
              f"{rz['daily_breaches']:>16}{'PASS' if ok else '':>8}")

# =================================================================================================
# THE FUNDABLE WINDOW
# =================================================================================================
print("\n" + "=" * 118)
print("IS THERE A SIZE THAT WORKS?  needs RoR<=5%, return>=10%/yr, maxDD<=10%, zero daily breaches")
print("=" * 118)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'f min (10%/yr)':>17}{'f max (RoR 5%)':>17}"
      f"{'f max (DD 10%)':>17}{'window':>12}")
fund = []
grid_f = np.linspace(0.01, 2.0, 400)
for k, d in inp.items():
    f_ret = [f for f in grid_f if d["tpy"] * f * d["mu_s"] / 1e4 >= TARGET]
    f_ror = [f for f in grid_f if ror(d["mu_s"], d["sig"], f) <= 0.05]
    f_dd = [f for f in grid_f if realised(d["net"], d["idx"], f)["maxdd_initial"] <= DD_TOTAL]
    lo = min(f_ret) if f_ret else np.nan
    hi_r = max(f_ror) if f_ror else np.nan
    hi_d = max(f_dd) if f_dd else np.nan
    hi = np.nanmin([hi_r, hi_d])
    good = np.isfinite(lo) and np.isfinite(hi) and lo <= hi
    fund.append({"window": k[0], "H": k[1], "rule": k[2], "f_lo": lo, "f_hi": hi, "ok": good})
    print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{lo:>17.3f}{hi_r:>17.3f}{hi_d:>17.3f}"
          f"{('f in [%.2f, %.2f]' % (lo, hi)) if good else 'EMPTY':>12}")
FU = pd.DataFrame(fund)

# =================================================================================================
# THE WITHDRAWAL WARNING — ch22 key concept, and it is the FTMO payout model
# =================================================================================================
print("\n" + "=" * 118)
print("THE WITHDRAWAL TRAP (ch22): skim profit back to a flat bankroll and RoR becomes 100%.")
print("=" * 118)
kk = FU[FU.ok].iloc[0] if FU.ok.any() else None
if kk is not None:
    d = inp[(kk.window, kk.H, kk.rule)]
    f = float(np.clip((kk.f_lo + kk.f_hi) / 2, 0.01, 2.0))
    print(f"  using {kk.window} {kk.H}h rule {kk.rule} at f = {f:.2f}")
    print(f"{'policy':>34}{'RoR':>10}{'reading':>34}")
    print(f"{'let the bankroll compound':>34}{100*ror(d['mu_s'], d['sig'], f):>9.2f}%"
          f"{'the number above':>34}")
    print(f"{'skim everything above start':>34}{100.0:>9.2f}%"
          f"{'ch22: guaranteed ruin, eventually':>34}")
    print("  FTMO pays out profit and resets the account toward its starting balance, which is the")
    print("  second row. The math only protects a bankroll that is allowed to GROW.")
else:
    print("  no fundable rule to illustrate with.")

# =================================================================================================
# VERDICT
# =================================================================================================
print("\n" + "=" * 118)
print("--- pre-committed decision rule ---")
print(f"  rules with a non-empty fundable size window: {int(FU.ok.sum())} of {len(FU)}")
if FU.ok.any():
    print(FU[FU.ok].round(3).to_string(index=False))
verdict = "FUNDABLE AT SOME SIZE" if FU.ok.any() else "NOT FUNDABLE — no size satisfies both ends"
print(f"  VERDICT: {verdict}")
print("  Note: this uses the SHRUNK edge but a SINGLE number for it. Ch23 says that is still wrong,")
print("  because the 0.8-vs-2 BB/hr problem is exactly ours. That is the next cell.")
print("=" * 118)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

ff = np.linspace(0.02, 1.5, 200)
for i, k in enumerate(CANDS):
    d = inp[k]
    ax[0].plot(ff, [100 * ror(d["mu_s"], d["sig"], f) for f in ff], lw=2,
               color=PAL[i % len(PAL)], label=f"{k[0]} {k[1]}h {k[2]}")
ax[0].axhline(5, color=PAL[5], ls="--", lw=1.4, label="5% tolerance")
ax[0].set_xlabel("position size f (notional as a fraction of the account)")
ax[0].set_ylabel("risk of ruin, %")
ax[0].set_yscale("log")
ax[0].set_title("Eq 22.4 — halving size squares the safety\n(log scale; f is in the denominator)")
ax[0].legend(frameon=False, fontsize=8)

k = CANDS[0]
d = inp[k]
for i, f in enumerate([0.10, 0.25, 0.50, 1.00]):
    rz = realised(d["net"], d["idx"], f)
    ax[1].plot(grid[d["idx"]], 100 * (rz["eq"] - 1), lw=1.4, color=PAL[i % len(PAL)],
               label=f"f={f:.2f}  maxDD {100*rz['maxdd_initial']:.1f}%")
ax[1].axhline(-100 * DD_TOTAL, color=PAL[5], ls="--", lw=1.4, label="FTMO -10% floor")
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].set_ylabel("account, % from start")
ax[1].set_title(f"The realised path, {k[0]} {k[1]}h rule {k[2]}\nfat tails the formula does not see")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 16, "risk_of_ruin")
