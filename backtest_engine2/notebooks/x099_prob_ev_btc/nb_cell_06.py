# =================================================================================================
# x099 CELL 6 — ABLATION: the SAME distribution machinery, with the volatility feature ON and OFF.
#
# WHY THIS EXISTS. Cell 5 conditioned the predictive distribution on a volatility bucket and the EV
# came out ANTI-predictive (rho -0.42 at 24h, -0.66 at 48h). I claimed cells 2-4 already provided the
# unconditional baseline. That was wrong, and the user caught it: cell 2 was 3-bucket counting and
# cells 3-4 were point forecasts (trailing mean/median/trim). NEITHER built a predictive CDF and
# NEITHER used the EV decomposition. So no like-for-like unconditional baseline exists, which means
# cell 5's result cannot yet be attributed to the feature at all.
#
# THE ABLATION, changing exactly one thing:
#   FEATURE ON   the forecast distribution = earlier bars IN THE SAME VOLATILITY BUCKET  (cell 5)
#   FEATURE OFF  the forecast distribution = ALL earlier bars                            (this cell)
# Everything else is byte-identical: same EV decomposition, same per-bar cost, same walk-forward
# alignment, same deciles, same within-year test, same horizons.
#
# WHAT EACH OUTCOME WOULD MEAN
#   rho similar ON and OFF   -> the feature contributed nothing; cell 5's inversion is a property of
#                               the EV construction itself, not of conditioning on volatility.
#   rho differs sharply      -> the feature is doing the work, and cell 5's inversion is really a
#                               statement about volatility predicting forward returns.
#
# DECISION RULE, pre-committed before running:
#   FEATURE ADDS NOTHING  |rho_on - rho_off| < 0.15 at EVERY horizon.
#   FEATURE MATTERS       |rho_on - rho_off| > 0.30 at >= 2 horizons.
#   INCONCLUSIVE          anything between.
#
# SELECTION CARDINALITY: 3 horizons x 2 settings = 6, but the 3 ON cells were already counted in
# cell 5, so this adds 3. Appended to TRIALS.md.
#
# Reuses cells 1-5: H, VOL_LB, N_BUCKETS, MIN_HIST, HZ, wilson, np, pd, plt, cellplot, PAL, GRAY.
# TRAIN only.
# =================================================================================================
from scipy.stats import spearmanr


def predictive_distribution_ab(rbp, cost, use_feature):
    """Cell 5's function with ONE switch. use_feature=False makes the historical sample every
    earlier bar instead of only the earlier bars in the same volatility bucket.

    No look-ahead either way: vol[t] uses returns[t-VOL_LB:t] (strictly before t), bucket thresholds
    come from past volatility only, and the historical sample is always indices < t.
    """
    n = len(rbp)
    vol = np.full(n, np.nan)
    for t in range(VOL_LB, n):
        vol[t] = rbp[t - VOL_LB:t].std(ddof=1)

    out = {k: np.full(n, np.nan) for k in ["ev_long", "ev_short", "mean", "p_up", "p_dn", "n_hist"]}
    for t in range(MIN_HIST, n):
        if not np.isfinite(vol[t]):
            continue
        hist = np.arange(VOL_LB, t)
        hist = hist[np.isfinite(vol[hist])]
        if len(hist) < 100:
            continue

        if use_feature:
            thr = np.quantile(vol[hist], np.linspace(0, 1, N_BUCKETS + 1)[1:-1])
            same = hist[np.searchsorted(thr, vol[hist]) == int(np.searchsorted(thr, vol[t]))]
        else:
            same = hist                                   # <-- the ONLY difference
        if len(same) < 60:
            continue

        d, c = rbp[same], cost[t]
        up, dn = d > c, d < -c
        side = ~up & ~dn
        e_up = d[up].mean() if up.any() else 0.0
        e_dn = d[dn].mean() if dn.any() else 0.0
        e_sd = d[side].mean() if side.any() else 0.0
        core = up.mean() * e_up + side.mean() * e_sd + dn.mean() * e_dn

        out["mean"][t] = d.mean()
        out["ev_long"][t], out["ev_short"][t] = core - c, -core - c
        out["p_up"][t], out["p_dn"][t] = up.mean(), dn.mean()
        out["n_hist"][t] = len(same)
    return out


def evaluate(h, P):
    """Identical scoring to cell 5: deciles, top decile, and the within-year version."""
    d = H[h]
    m = np.isfinite(P["ev_long"])
    ev = np.maximum(P["ev_long"], P["ev_short"])[m]
    side = np.where(P["ev_long"][m] >= P["ev_short"][m], 1.0, -1.0)
    net = side * d["rbp"][m] - d["cost"][m]
    dt = d["dates"][m]

    dec = pd.qcut(ev, 10, labels=False, duplicates="drop")
    de = np.array([ev[dec == q].mean() for q in np.unique(dec)])
    dn_ = np.array([net[dec == q].mean() for q in np.unique(dec)])
    top = net[dec == dec.max()]
    t_se = top.std(ddof=1) / np.sqrt(len(top))

    sp = []
    for yr in np.unique(dt.year):
        mm = dt.year == yr
        if mm.sum() < 40:
            continue
        q = max(1, int(0.2 * mm.sum()))
        o = np.argsort(ev[mm])
        sp.append(net[mm][o[-q:]].mean() - net[mm][o[:q]].mean())
    sp = np.array(sp)
    return {"n": int(m.sum()), "pos_EV_%": 100 * np.mean(ev > 0),
            "rho": spearmanr(de, dn_).statistic, "top_net": top.mean(),
            "top_t": top.mean() / t_se, "all_net": net.mean(),
            "yr_spread": sp.mean() if len(sp) else np.nan,
            "yr_pct_pos": 100 * (sp > 0).mean() if len(sp) else np.nan,
            "yrs": len(sp)}, (ev, net, dec, de, dn_)


rows, curves = [], {}
for h in HZ:
    d = H[h]
    for use in (True, False):
        P = predictive_distribution_ab(d["rbp"], d["cost"], use)
        r, cur = evaluate(h, P)
        r.update({"horizon": h, "feature": "vol bucket" if use else "OFF (all history)",
                  "median_hist": float(np.nanmedian(P["n_hist"]))})
        rows.append(r)
        curves[(h, use)] = cur

A = pd.DataFrame(rows).set_index(["horizon", "feature"])[
    ["n", "median_hist", "pos_EV_%", "rho", "top_net", "top_t", "all_net",
     "yr_spread", "yr_pct_pos", "yrs"]]
print("=" * 108)
print("ABLATION — identical machinery, volatility conditioning ON vs OFF")
print("=" * 108)
print(A.round(3).to_string())

print("\n" + "=" * 108)
print("THE COMPARISON THAT MATTERS")
print("=" * 108)
print(f"{'horizon':>9}{'rho ON':>10}{'rho OFF':>10}{'delta':>9}"
      f"{'topnet ON':>12}{'topnet OFF':>12}{'histdepth ON':>14}{'histdepth OFF':>15}")
deltas = {}
for h in HZ:
    on = A.loc[(h, "vol bucket")]
    off = A.loc[(h, "OFF (all history)")]
    deltas[h] = on.rho - off.rho
    print(f"{h:>9}{on.rho:>10.3f}{off.rho:>10.3f}{on.rho-off.rho:>9.3f}"
          f"{on.top_net:>12.2f}{off.top_net:>12.2f}{on.median_hist:>14.0f}{off.median_hist:>15.0f}")

mx = max(abs(v) for v in deltas.values())
n_big = sum(1 for v in deltas.values() if abs(v) > 0.30)
verdict = ("FEATURE ADDS NOTHING" if mx < 0.15 else
           ("FEATURE MATTERS" if n_big >= 2 else "INCONCLUSIVE"))
print("\n--- pre-committed decision rule ---")
print(f"  largest |rho_on - rho_off| ......... {mx:.3f}   (adds-nothing flag at <0.15)")
print(f"  horizons with |delta| > 0.30 ...... {n_big} of {len(HZ)}   (matters flag at >=2)")
print(f"  VERDICT: {verdict}")

print("\nDECILE TABLES, feature OFF (the missing unconditional baseline)")
for h in HZ:
    ev, net, dec, de, dn_ = curves[(h, False)]
    print(f"\n  {h}")
    print(f"    {'decile':>7}{'fcst EV bp':>13}{'realised bp':>14}{'95% CI':>24}{'n':>7}")
    for i, q in enumerate(np.unique(dec)):
        v = net[dec == q]
        se = v.std(ddof=1) / np.sqrt(len(v))
        print(f"    {i+1:>7}{de[i]:>13.2f}{v.mean():>14.2f}   "
              f"[{v.mean()-1.96*se:>9.2f},{v.mean()+1.96*se:>9.2f}]{len(v):>7}")

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

for i, h in enumerate(HZ):
    for use, ls, mk in [(True, "-", "o"), (False, "--", "s")]:
        ev, net, dec, de, dn_ = curves[(h, use)]
        ax[0].plot(de, dn_, ls=ls, marker=mk, ms=4, lw=1.5, color=PAL[i],
                   label=f"{h} {'vol-conditioned' if use else 'unconditional'}")
ax[0].axhline(0, color=GRAY, ls=":", lw=1.4)
ax[0].set_xlabel("EV from the distribution, bp (net of cost)")
ax[0].set_ylabel("what actually happened, bp")
ax[0].set_title("Same machinery, feature on (solid) vs off (dashed)\noverlapping lines = the feature changed nothing")
ax[0].legend(frameon=False, fontsize=8, ncol=2)

x = np.arange(len(HZ))
w = 0.36
ax[1].bar(x - w / 2, [A.loc[(h, "vol bucket")].rho for h in HZ], width=w, color=PAL[0],
          label="vol-conditioned")
ax[1].bar(x + w / 2, [A.loc[(h, "OFF (all history)")].rho for h in HZ], width=w, color=GRAY,
          label="unconditional")
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].set_xticks(x)
ax[1].set_xticklabels(HZ)
ax[1].set_xlabel("horizon")
ax[1].set_ylabel("rank corr, forecast EV vs realised")
ax[1].set_title(f"Did the feature do the work?\nlargest gap {mx:.2f} — {verdict.lower()}")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 6, "ablation_feature_on_off")
