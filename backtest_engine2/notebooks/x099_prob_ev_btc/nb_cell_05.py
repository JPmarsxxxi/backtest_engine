# =================================================================================================
# x099 CELL 5 — a PROPER predictive distribution (CDF), conditional on a feature, and EV computed
#               from it the right way.
#
# WHAT WAS WRONG BEFORE, stated plainly so this cell can be checked against it:
#   cell 2 produced 3 probabilities (up/side/down) and nothing else — a PMF over three crude buckets.
#   cells 3-4 then QUIETLY DROPPED the probabilities and used a single point forecast (trailing
#   mean/median) with EV = |forecast| - cost. So the "EV" work never used a distribution at all, and
#   no CDF was ever computed. The conditional expectations — HOW BIG the move is when it goes your
#   way — were missing entirely, and those are half of what EV is made of.
#
# EV, done properly:
#       EV_long = P(up) * E[move | up] + P(side) * E[move | side] + P(down) * E[move | down] - cost
#   The cell ASSERTS this equals (mean of the predictive distribution - cost), which is the identity
#   it must satisfy. If that assert fails, the distribution machinery is wrong and nothing else in
#   the cell should be believed.
#
# THE PREDICTIVE DISTRIBUTION
#   For each bar t we need a distribution for the move at t, using only information before t.
#     1. trailing volatility  vol[t] = std(returns[t-VOL_LB : t])   <- strictly before t
#     2. bucket it            thresholds = quantiles of PAST vol only (expanding, never full-sample)
#     3. the forecast CDF     = empirical distribution of the returns of ALL EARLIER BARS that sat
#                               in the same volatility bucket
#   Non-parametric, no distributional assumption, and it gives the whole CDF rather than 3 buckets.
#
#   WHY BUCKETS AND NOT r/vol:  the obvious move is to divide returns by trailing vol. This repo has
#   already been burned by exactly that — #045 artifact 2: "the vol-normalised target is biased
#   whenever the conditioning variable correlates with trailing vol (vol mean-reverts, so dividing by
#   an unusually small denominator manufactures large normalised moves)"; a measure read 1.48 on the
#   divided target and INVERTED to 0.78 once measured properly. The banked fix was "rank within
#   matched vol bins". Bucketing is that fix. No division happens anywhere in this cell.
#
# HORIZONS: 12h, 24h, 48h. Cell 4 measured avg_move/cost as 0.10 (1h) -> 1.94 (7d); anything below
#   1.0 cannot pay for its own round trip whatever the signal, so 1h/6h are excluded on arithmetic.
#   12h (0.74) is kept deliberately as a CONTROL that should fail. 7d excluded: only 291 bars.
#
# DECISION RULE, pre-committed before running:
#   SUPPORTED    for >=1 horizon: decile rho > 0.6 AND top-decile net > 0 with t > 2 AND the
#                within-year top-minus-bottom spread positive in >=70% of years.
#   REFUTED      rho < 0.3 at every horizon, OR no top decile reaches t > 1.
#   INCONCLUSIVE anything else — including "works pooled, dies within-year", which is the calendar
#                artifact cell 4 already caught once.
#
# SELECTION CARDINALITY: 3 horizons x 1 configuration = 3. Deliberately small. Appended to TRIALS.md.
#
# Reuses from cells 1-4: H, spread_bp, wilson, np, pd, plt, cellplot, PAL, GRAY. TRAIN only.
# =================================================================================================
from scipy.stats import spearmanr, ks_2samp

VOL_LB = 30            # bars of trailing volatility, knowable at t
N_BUCKETS = 3          # low / mid / high volatility
MIN_HIST = 250         # bars of history before the first forecast is made
HZ = ["12h", "24h", "48h"]


def predictive_distribution(rbp, cost):
    """Walk-forward conditional predictive distribution for every bar.

    Returns per-bar arrays. At bar t everything is built from indices < t only:
        vol[t]      std of returns[t-VOL_LB : t]                        (excludes t)
        bucket[t]   which vol tercile, using quantiles of PAST vol only (expanding)
        the CDF     empirical distribution of returns of earlier bars in the same bucket
    """
    n = len(rbp)
    vol = np.full(n, np.nan)
    for t in range(VOL_LB, n):
        vol[t] = rbp[t - VOL_LB:t].std(ddof=1)          # strictly before t — no look-ahead

    out = {k: np.full(n, np.nan) for k in
           ["ev_long", "ev_short", "mean", "p_up", "p_dn", "p_side",
            "e_up", "e_dn", "e_side", "bucket", "n_hist", "p_gt2c", "p_gt3c"]}

    for t in range(MIN_HIST, n):
        if not np.isfinite(vol[t]):
            continue
        hist = np.arange(VOL_LB, t)                      # candidate earlier bars
        hist = hist[np.isfinite(vol[hist])]
        if len(hist) < 100:
            continue

        # bucket thresholds from PAST volatility only — never the full sample
        thr = np.quantile(vol[hist], np.linspace(0, 1, N_BUCKETS + 1)[1:-1])
        b_t = int(np.searchsorted(thr, vol[t]))
        b_hist = np.searchsorted(thr, vol[hist])
        same = hist[b_hist == b_t]
        if len(same) < 60:
            continue

        d = rbp[same]                                     # <-- THE PREDICTIVE DISTRIBUTION (a sample)
        c = cost[t]

        up, dn = d > c, d < -c
        side = ~up & ~dn
        p_up, p_dn, p_side = up.mean(), dn.mean(), side.mean()
        e_up = d[up].mean() if up.any() else 0.0
        e_dn = d[dn].mean() if dn.any() else 0.0
        e_side = d[side].mean() if side.any() else 0.0

        # EV from the decomposition the user asked for
        ev_long = p_up * e_up + p_side * e_side + p_dn * e_dn - c
        ev_short = -(p_up * e_up + p_side * e_side + p_dn * e_dn) - c

        out["mean"][t] = d.mean()
        out["ev_long"][t], out["ev_short"][t] = ev_long, ev_short
        out["p_up"][t], out["p_dn"][t], out["p_side"][t] = p_up, p_dn, p_side
        out["e_up"][t], out["e_dn"][t], out["e_side"][t] = e_up, e_dn, e_side
        out["bucket"][t], out["n_hist"][t] = b_t, len(same)
        out["p_gt2c"][t] = np.mean(np.abs(d) > 2 * c)     # CDF read at 2x cost
        out["p_gt3c"][t] = np.mean(np.abs(d) > 3 * c)     # CDF read at 3x cost
    return out, vol


# =================================================================================================
# 1. Build, and CHECK THE IDENTITY. If EV != mean - cost the machinery is wrong.
# =================================================================================================
PD, VOL = {}, {}
for h in HZ:
    d = H[h]
    PD[h], VOL[h] = predictive_distribution(d["rbp"], d["cost"])
    m = np.isfinite(PD[h]["ev_long"])
    lhs = PD[h]["ev_long"][m]
    rhs = PD[h]["mean"][m] - d["cost"][m]
    err = np.abs(lhs - rhs).max()
    assert err < 1e-9, f"{h}: EV decomposition != mean - cost, max err {err}"
    print(f"{h:>4}: {m.sum():>5,} forecasts   IDENTITY OK (max err {err:.2e})   "
          f"median hist depth {np.nanmedian(PD[h]['n_hist']):.0f} bars")

# =================================================================================================
# 2. Does the feature actually change the distribution? (if not, conditioning is pointless)
# =================================================================================================
print("\n" + "=" * 104)
print("2. DOES VOLATILITY CHANGE THE DISTRIBUTION OF THE NEXT MOVE?")
print("   descriptive, computed on TRAIN — if the buckets look identical, conditioning buys nothing")
print("=" * 104)
print(f"{'horizon':>8}{'bucket':>8}{'n':>7}{'mean bp':>10}{'sd bp':>9}{'P(up)':>8}{'P(dn)':>8}"
       f"{'P(|m|>2c)':>11}{'KS vs low':>11}")
for h in HZ:
    d = H[h]
    v = VOL[h]
    ok = np.isfinite(v)
    thr = np.quantile(v[ok], [1 / 3, 2 / 3])
    b = np.where(ok, np.searchsorted(thr, v), -1)
    ref = d["rbp"][b == 0]
    for bb in range(N_BUCKETS):
        m = b == bb
        r_, c_ = d["rbp"][m], d["cost"][m]
        ks = ks_2samp(r_, ref).pvalue if bb > 0 else np.nan
        print(f"{h:>8}{bb:>8}{m.sum():>7,}{r_.mean():>10.2f}{r_.std():>9.1f}"
              f"{100*np.mean(r_ > c_):>8.1f}{100*np.mean(r_ < -c_):>8.1f}"
              f"{100*np.mean(np.abs(r_) > 2*c_):>11.1f}"
              f"{('%.4f' % ks) if bb > 0 else '—':>11}")

# =================================================================================================
# 3. THE TEST — do the bars this says are +EV actually pay?
# =================================================================================================
print("\n" + "=" * 104)
print("3. DO +EV BARS PAY?   (pooled deciles, then the within-year version cell 4 showed is decisive)")
print("=" * 104)
res, store = [], {}
for h in HZ:
    d = H[h]
    P = PD[h]
    m = np.isfinite(P["ev_long"])
    ev = np.maximum(P["ev_long"], P["ev_short"])[m]
    side = np.where(P["ev_long"][m] >= P["ev_short"][m], 1.0, -1.0)
    net = side * d["rbp"][m] - d["cost"][m]
    dt = d["dates"][m]

    dec = pd.qcut(ev, 10, labels=False, duplicates="drop")
    de = np.array([ev[dec == q].mean() for q in np.unique(dec)])
    dn_ = np.array([net[dec == q].mean() for q in np.unique(dec)])
    rho = spearmanr(de, dn_).statistic
    top = net[dec == dec.max()]
    t_se = top.std(ddof=1) / np.sqrt(len(top))

    # within-year: rank inside each year so a bull market cannot masquerade as skill
    sp = []
    for yr in np.unique(dt.year):
        mm = dt.year == yr
        if mm.sum() < 40:
            continue
        ey, ny = ev[mm], net[mm]
        q = max(1, int(0.2 * len(ey)))
        o = np.argsort(ey)
        sp.append(ny[o[-q:]].mean() - ny[o[:q]].mean())
    sp = np.array(sp)
    sp_t = sp.mean() / (sp.std(ddof=1) / np.sqrt(len(sp))) if len(sp) > 2 else np.nan

    res.append({"horizon": h, "n": int(m.sum()), "pos_EV_%": 100 * np.mean(ev > 0),
                "rho": rho, "top_net": top.mean(), "top_t": top.mean() / t_se,
                "all_net": net.mean(), "yr_spread": sp.mean(),
                "yr_pct_pos": 100 * (sp > 0).mean(), "yr_t": sp_t, "yrs": len(sp)})
    store[h] = (ev, net, dec, de, dn_, dt, sp)

R = pd.DataFrame(res).set_index("horizon")
print(R.round(3).to_string())
print("\n  rho        rank corr of forecast EV vs realised net across deciles (want > 0.6)")
print("  top_net    realised bp in the highest-EV decile (want > 0, t > 2)")
print("  all_net    realised bp trading every bar — the always-on benchmark")
print("  yr_*       the within-year version: any slow confound is differenced away")

for h in HZ:
    ev, net, dec, de, dn_, dt, sp = store[h]
    print(f"\n  DECILES — {h}")
    print(f"    {'decile':>7}{'fcst EV bp':>13}{'realised bp':>14}{'95% CI':>24}{'n':>7}")
    for i, q in enumerate(np.unique(dec)):
        v = net[dec == q]
        se = v.std(ddof=1) / np.sqrt(len(v))
        print(f"    {i+1:>7}{de[i]:>13.2f}{v.mean():>14.2f}   "
              f"[{v.mean()-1.96*se:>9.2f},{v.mean()+1.96*se:>9.2f}]{len(v):>7}")

# =================================================================================================
# VERDICT
# =================================================================================================
sup = R[(R.rho > 0.6) & (R.top_net > 0) & (R.top_t > 2) & (R.yr_pct_pos >= 70)]
ref = bool((R.rho < 0.3).all() or (R.top_t < 1).all())
verdict = "SUPPORTED" if len(sup) else ("REFUTED" if ref else "INCONCLUSIVE")
print("\n" + "=" * 104)
print("--- pre-committed decision rule ---")
for h in HZ:
    r_ = R.loc[h]
    print(f"  {h:>4}  rho {r_.rho:+.3f}   top_net {r_.top_net:+8.2f} (t {r_.top_t:+.2f})   "
          f"within-year {r_.yr_spread:+8.2f} bp, {r_.yr_pct_pos:.0f}% of {int(r_.yrs)} yrs positive")
print(f"  horizons meeting ALL of rho>0.6, top_net>0, t>2, >=70% years: {list(sup.index)}")
print(f"  VERDICT: {verdict}")
print("=" * 104)

# =================================================================================================
# PLOT — the CDF itself (left), and whether +EV paid (right)
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

d = H["24h"]
v = VOL["24h"]
ok = np.isfinite(v)
thr = np.quantile(v[ok], [1 / 3, 2 / 3])
b = np.where(ok, np.searchsorted(thr, v), -1)
for bb, lab in enumerate(["low vol", "mid vol", "high vol"]):
    x = np.sort(d["rbp"][b == bb])
    ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=PAL[bb], lw=1.8, label=lab)
cmean = d["cost"].mean()
ax[0].axvline(cmean, color=GRAY, ls="--", lw=1.2)
ax[0].axvline(-cmean, color=GRAY, ls="--", lw=1.2)
ax[0].axhline(0.5, color=GRAY, ls=":", lw=1.0)
ax[0].set_xlim(-800, 800)
ax[0].set_xlabel("next-day move, bp")
ax[0].set_ylabel("cumulative probability")
ax[0].set_title("The CDF, conditional on today's volatility (24h)\ndashed lines = the cost band; the curves differ in WIDTH, not in centre")
ax[0].legend(frameon=False, fontsize=9)

for i, h in enumerate(HZ):
    ev, net, dec, de, dn_, dt, sp = store[h]
    errs = [net[dec == q].std(ddof=1) / np.sqrt((dec == q).sum()) * 1.96 for q in np.unique(dec)]
    ax[1].errorbar(de, dn_, yerr=errs, marker="o", capsize=3, lw=1.4, color=PAL[i], label=h)
ax[1].axhline(0, color=GRAY, ls="--", lw=1.4)
ax[1].set_xlabel("EV computed from the distribution, bp (net of cost)")
ax[1].set_ylabel("what actually happened, bp")
ax[1].set_title("Do the bars the distribution calls +EV actually pay?\nrising and above zero on the right = yes")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 5, "conditional_cdf_and_ev")
