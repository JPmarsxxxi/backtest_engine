# =================================================================================================
# x099 CELL 4 — is cell 3's rising decile line REAL, or is it the calendar in disguise?
#              ... and does anything change at COARSER horizons (48h, 7d)?
#
# THE SUSPICION (raised at the end of cell 3, testing it here rather than assuming either way):
#   forecast EV = trailing_return - cost.  Cost is NOT constant: it is 10,000/price + fees, so cost
#   is LOW when BTC is EXPENSIVE.  BTC was expensive late in the sample.  So sorting bars by EV may
#   partly be sorting them by DATE, dumping the 2020-21 bull run into the top decile and producing a
#   rising line with no forecasting skill in it at all.
#
# THREE CHECKS, weakest to strongest
#   B. CALENDAR CONCENTRATION  where in time does the top EV decile actually come from?
#                              A skill-free calendar artifact piles up in one or two years.
#   C. CONSTANT COST           re-run the identical decile test with cost frozen at its sample mean,
#                              so cost variation CANNOT drive the sort. Does rho survive?
#   D. WITHIN-YEAR (decisive)  rank bars by forecast INSIDE each calendar year, then measure
#                              top-decile minus bottom-decile realised return, per year. Any slow
#                              confound - price level, cost drift, regime - is differenced away,
#                              because it is nearly constant within a year. If the spread is
#                              positive in most years, the effect is not the calendar.
#
# PLUS: horizons 48h and 7d added to H, so block A/C of cell 3 extend to the coarse end. Cell 3
# showed avg_move/cost rising with horizon (0.10 at 1h -> 1.13 at 24h); the question is whether it
# keeps rising, since a fixed per-trade toll is amortised over a bigger move.
#
# DECISION RULE, pre-committed before running:
#   CONFOUND CONFIRMED  top EV decile has >40% of its bars in a single year AND mean rho across the
#                       grid falls below 0.20 once cost is frozen.
#   EFFECT SURVIVES     within-year top-minus-bottom spread is positive in >=70% of years AND the
#                       mean yearly spread has t > 2.
#   INCONCLUSIVE        anything else, including "survives constant cost but not within-year".
#
# Reuses from cells 1-3: m1, H, rolling_stat, spread_bp, COMM_BP, SWAP_BP, rolls, wilson, LOOKBACKS_D,
# FORECASTERS, KS, np, pd, plt, cellplot, PAL, GRAY.  TRAIN only.
# =================================================================================================

# -------------------------------------------------------------------------------------------------
# A. extend the horizon ladder to the coarse end
# -------------------------------------------------------------------------------------------------
NEW_H = [("48h", "48h", 0.5), ("7d", "7D", 1 / 7)]
for label, rule, bpd in NEW_H:
    s = m1["close"].resample(rule).last().dropna()
    r = s.pct_change().dropna()
    t1, t0 = r.index, s.index[:-1]
    n_roll = np.searchsorted(rolls, t1, "right") - np.searchsorted(rolls, t0, "right")
    p_in, p_out = s.values[:-1], s.values[1:]
    c_bp = spread_bp(p_in) + spread_bp(p_out) + COMM_BP + SWAP_BP * n_roll
    rbp = r.values * 1e4
    H[label] = {"dates": t1, "rbp": rbp, "cost": c_bp, "bpd": bpd,
                "y": np.where(rbp > c_bp, 0, np.where(rbp < -c_bp, 2, 1))}

ORDER = ["1h", "6h", "12h", "24h", "48h", "7d"]
print("=" * 104)
print("A. THE FULL HORIZON LADDER — does a bigger move outrun a fixed toll?")
print("=" * 104)
print(f"{'horizon':>8}{'n':>8}{'mean bp':>10}{'median bp':>11}{'cost bp':>9}{'mean/cost':>11}"
      f"{'med|move|':>11}{'P(|m|>3x)':>11}{'up-dn pp':>10}")
for h in ORDER:
    d = H[h]
    r_, c_ = d["rbp"], d["cost"]
    up, dn = 100 * np.mean(r_ > c_), 100 * np.mean(r_ < -c_)
    print(f"{h:>8}{len(r_):>8,}{r_.mean():>10.2f}{np.median(r_):>11.2f}{c_.mean():>9.2f}"
          f"{r_.mean()/c_.mean():>11.2f}{np.median(np.abs(r_)):>11.1f}"
          f"{100*np.mean(np.abs(r_) > 3*c_):>11.1f}{up-dn:>10.2f}")

# -------------------------------------------------------------------------------------------------
# B/C/D — build the grid once, then run all three checks off it
# -------------------------------------------------------------------------------------------------
from scipy.stats import spearmanr


def build(h, llab, days, fk, const_cost):
    d = H[h]
    r_, bpd = d["rbp"], d["bpd"]
    c_ = np.full_like(r_, d["cost"].mean()) if const_cost else d["cost"]
    L = int(round(days * bpd))
    if L < 20 or L >= len(r_) - 100:
        return None
    f = rolling_stat(r_, L, fk)
    ok = ~np.isnan(f)
    side = np.where(f >= 0, 1.0, -1.0)
    ev = np.abs(f) - c_                       # EV of the better action
    net = side * r_ - c_
    m = ok & np.isfinite(ev) & np.isfinite(net)
    if m.sum() < 200:
        return None
    return f[m], ev[m], net[m], d["dates"][m]


print("\n" + "=" * 104)
print("B. CALENDAR CONCENTRATION — where in time does the top EV decile come from?")
print("   a skill-free calendar artifact piles into one or two years")
print("=" * 104)
conc = {}
for h in ["12h", "24h"]:
    for llab, days in LOOKBACKS_D:
        for fk in ["mean", "median"]:
            b = build(h, llab, days, fk, const_cost=False)
            if b is None:
                continue
            f_, ev_, net_, dt_ = b
            dec = pd.qcut(ev_, 10, labels=False, duplicates="drop")
            top = dt_[dec == dec.max()]
            share = pd.Series(top.year).value_counts(normalize=True).sort_index() * 100
            conc[(h, llab, fk)] = share
            top_yr, top_share = share.idxmax(), share.max()
            base = pd.Series(dt_.year).value_counts(normalize=True).sort_index() * 100
            print(f"  {h:>4}/{llab:>4}/{fk:<7} top decile n={len(top):>5}  "
                  f"most-loaded year {top_yr} at {top_share:5.1f}%  (that year is "
                  f"{base.get(top_yr, 0):4.1f}% of all bars)   {'<-- CONCENTRATED' if top_share > 40 else ''}")

print("\n" + "=" * 104)
print("C. CONSTANT COST — freeze cost at its sample mean so it cannot drive the sort")
print("=" * 104)
rows = []
for h in ORDER:
    for llab, days in LOOKBACKS_D:
        for fk in FORECASTERS:
            for cc in (False, True):
                b = build(h, llab, days, fk, const_cost=cc)
                if b is None:
                    continue
                f_, ev_, net_, dt_ = b
                dec = pd.qcut(ev_, 10, labels=False, duplicates="drop")
                de = np.array([ev_[dec == q].mean() for q in np.unique(dec)])
                dn = np.array([net_[dec == q].mean() for q in np.unique(dec)])
                rows.append({"horizon": h, "lookback": llab, "fcst": fk,
                             "cost": "const" if cc else "real",
                             "rho": spearmanr(de, dn).statistic, "top_net": dn[-1]})
cg = pd.DataFrame(rows)
piv = cg.pivot_table(index=["horizon"], columns="cost", values="rho", aggfunc="mean").reindex(ORDER)
piv["delta"] = piv["const"] - piv["real"]
print(piv.round(3).to_string())
mean_real, mean_const = cg[cg.cost == "real"].rho.mean(), cg[cg.cost == "const"].rho.mean()
print(f"\n  mean rho across the whole grid:  real cost {mean_real:+.3f}   frozen cost {mean_const:+.3f}"
      f"   change {mean_const-mean_real:+.3f}")
print(f"  cells with rho > 0:  real {100*(cg[cg.cost=='real'].rho>0).mean():.0f}%   "
      f"frozen {100*(cg[cg.cost=='const'].rho>0).mean():.0f}%")

print("\n" + "=" * 104)
print("D. WITHIN-YEAR TEST (decisive) — rank INSIDE each year, so any slow confound differences out")
print("=" * 104)
yr_rows = []
for h in ORDER:
    for llab, days in LOOKBACKS_D:
        for fk in FORECASTERS:
            b = build(h, llab, days, fk, const_cost=True)     # frozen cost, belt and braces
            if b is None:
                continue
            f_, ev_, net_, dt_ = b
            yrs, spreads = [], []
            for yr in np.unique(dt_.year):
                m = dt_.year == yr
                if m.sum() < 60:
                    continue
                fy, ny = f_[m], net_[m]
                q = max(1, int(0.1 * len(fy)))
                o = np.argsort(fy)
                spreads.append(ny[o[-q:]].mean() - ny[o[:q]].mean())
                yrs.append(yr)
            if len(spreads) < 4:
                continue
            sp = np.array(spreads)
            se = sp.std(ddof=1) / np.sqrt(len(sp))
            yr_rows.append({"horizon": h, "lookback": llab, "fcst": fk, "yrs": len(sp),
                            "mean_spread": sp.mean(), "pct_pos": 100 * (sp > 0).mean(),
                            "t": sp.mean() / se if se > 0 else np.nan})
yd = pd.DataFrame(yr_rows)
print(yd.set_index(["horizon", "lookback", "fcst"]).round(2).to_string())
print(f"\n  mean_spread = top-decile minus bottom-decile realised bp, averaged over years")
print(f"  pct_pos     = share of years where that spread was positive (want >= 70%)")
print(f"\n  ACROSS ALL {len(yd)} COMBOS: mean spread {yd.mean_spread.mean():+.2f} bp   "
      f"combos with t>2: {int((yd.t > 2).sum())}   combos with pct_pos>=70: {int((yd.pct_pos >= 70).sum())}")

# -------------------------------------------------------------------------------------------------
# VERDICT
# -------------------------------------------------------------------------------------------------
max_conc = max(s.max() for s in conc.values()) if conc else 0
confound = bool(max_conc > 40 and mean_const < 0.20)
survives = bool((yd.pct_pos >= 70).sum() >= 0.5 * len(yd) and (yd.t > 2).sum() >= 3)
verdict = "CONFOUND CONFIRMED" if confound else ("EFFECT SURVIVES" if survives else "INCONCLUSIVE")
print("\n" + "=" * 104)
print("--- pre-committed decision rule ---")
print(f"  worst calendar concentration in a top decile ..... {max_conc:.1f}%  (confound flag at >40%)")
print(f"  mean rho with cost FROZEN ........................ {mean_const:+.3f}  (confound flag at <0.20)")
print(f"  combos with >=70% positive years ................. {int((yd.pct_pos>=70).sum())} of {len(yd)}")
print(f"  combos with within-year t > 2 .................... {int((yd.t>2).sum())} of {len(yd)}")
print(f"  VERDICT: {verdict}")
print("=" * 104)

# -------------------------------------------------------------------------------------------------
# PLOT
# -------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

x = np.arange(len(ORDER))
mc = [H[h]["rbp"].mean() / H[h]["cost"].mean() for h in ORDER]
ax[0].bar(x, mc, color=[PAL[0] if v >= 1 else PAL[5] for v in mc])
ax[0].axhline(1.0, color=GRAY, ls="--", lw=1.4)
ax[0].annotate("pays for its own round trip", xy=(0.05, 1.06), fontsize=9, color="#52514e")
ax[0].set_xticks(x)
ax[0].set_xticklabels(ORDER)
ax[0].set_xlabel("horizon")
ax[0].set_ylabel("average move / cost")
ax[0].set_title("A fixed toll is amortised by holding longer\nred = the average bar cannot pay its own cost")

sub = yd.sort_values("mean_spread")
ax[1].barh(np.arange(len(sub)), sub.mean_spread,
           color=[PAL[0] if t > 2 else GRAY for t in sub.t])
ax[1].axvline(0, color=GRAY, lw=1.4)
ax[1].set_yticks([])
ax[1].set_xlabel("within-year top-minus-bottom decile, bp")
ax[1].set_title(f"Within-year test on all {len(yd)} combos\nblue = t>2; the calendar cannot explain these")

fig.tight_layout()
cellplot(fig, 4, "confound_check_and_coarse_horizons")
