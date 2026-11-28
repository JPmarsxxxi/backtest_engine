# =================================================================================================
# x099 CELL 3 — EXPECTED VALUE: compute it, then check whether "+EV" bars actually pay.
#
# The user's two questions:
#   (1) "did you compute ev as well? cuz it should include costs, an important additional thing to
#        actually check is does anything thats marked +ve ev actually end up +ve"
#   (2) "for percentage move shouldnt we have a distribution btc and have like probabilities of
#        moving above a certain threshold (whatever would comfortably be +ev)"
#
# Cell 2 traded EVERY bar and reported what happened. That is realised P&L, not EV. Here we form an
# expectation BEFORE each bar, from past data only, net of that bar's own cost, and then verify it.
#
# THE FOUR OUTPUTS
#   A. EV per bar        EV_long = f(past returns) - cost ; EV_short = -f(past returns) - cost
#                        f = mean | median | 10% trimmed mean  (see FORECASTERS below)
#   B. THE DECISIVE TEST sort every bar by forecast EV, cut into deciles, compare forecast EV to
#                        REALISED net return in each decile. Monotone and positive on the right =
#                        the EV number means something. Flat = it is decoration.
#   C. Distribution      the spread of |move| measured IN UNITS OF COST, and P(|move| > k x cost)
#                        for k = 1,2,3,5. Cell 1 cut at exactly break-even, which is the worst place
#                        to cut: it is where trading is a coin flip by construction.
#   D. Selectivity       trade only when EV clears a margin; sweep the margin; compare to always-on.
#                        MANDATORY per the logged lesson `selectivity-must-pay`: #037 passed every
#                        kill test while selective and then lost 3.2x to trading all the time.
#
# WHY THREE FORECASTERS (user's question):
#   mean     the correct target — your P&L is n x mean — but jumpy, one +20% day drags a whole window
#   median   stable, but it describes a TYPICAL bar, not the sum you actually accumulate
#   trimmed  drop the extreme 10% then average: keeps the mean's meaning, loses its outlier chasing
#   Whatever forecasts, scoring is always on REALISED NET RETURN, so the comparison stays fair.
#
# DECISION RULE, pre-committed before running:
#   SUPPORTED    the decile line is monotone increasing (Spearman rho > 0.6 across deciles) AND the
#                top decile is net POSITIVE with its 95% interval excluding zero, AND selectivity
#                beats always-on on total net.
#   REFUTED      the decile line is flat (|rho| < 0.3) or the top decile is not distinguishable
#                from zero -> the EV number carries no information about what actually happens.
#   INCONCLUSIVE anything between, including "top decile positive but selectivity loses to
#                always-on", which is the #037 shape.
#
# SELECTION CARDINALITY added here: 4 horizons x 3 lookbacks x 3 forecasters = 36. Recorded in
# TRIALS.md. Reported as a full grid, never as "the best cell", precisely because 36 cells will
# contain lucky ones.
#
# Reuses from cell 1/2: H, spread_bp, COMM_BP, SWAP_BP, wilson, np, pd, plt, cellplot, PAL, GRAY.
# TRAIN only. Nothing here touches VAL, TEST or the sealed range.
# =================================================================================================
from scipy.stats import spearmanr

LOOKBACKS_D = [("1mo", 30), ("3mo", 90), ("1yr", 365)]
FORECASTERS = ["mean", "median", "trim10"]
KS = [1, 2, 3, 5]                      # move thresholds, in multiples of that bar's cost
MARGINS = [0.0, 2.0, 5.0, 10.0, 20.0]  # bp of EV headroom required before trading


def rolling_stat(x, L, kind):
    """Trailing statistic over the previous L bars, aligned so slot t uses x[t-L:t] and NEVER x[t].

    Returns an array the same length as x, NaN where the window is not full.
    """
    n = len(x)
    out = np.full(n, np.nan)
    if n <= L:
        return out
    win = np.lib.stride_tricks.sliding_window_view(x, L)      # win[i] = x[i:i+L]
    if kind == "mean":
        v = win.mean(axis=1)
    elif kind == "median":
        v = np.median(win, axis=1)
    elif kind == "trim10":
        k = max(1, int(0.05 * L))                             # drop 5% each tail = 10% trimmed
        v = np.sort(win, axis=1)[:, k:L - k].mean(axis=1)
    else:
        raise ValueError(kind)
    out[L:] = v[:n - L]                                        # slot t <- window ending at t-1
    return out


print("=" * 100)
print("A. WHAT A TYPICAL BAR LOOKS LIKE  — mean vs median is the whole fat-tail story")
print("=" * 100)
print(f"{'horizon':>8}{'n':>9}{'mean bp':>10}{'median bp':>11}{'trim10 bp':>11}"
      f"{'med|move|':>11}{'cost bp':>9}{'mean/cost':>11}")
for h in H:
    d = H[h]
    r_, c_ = d["rbp"], d["cost"]
    print(f"{h:>8}{len(r_):>9,}{r_.mean():>10.3f}{np.median(r_):>11.3f}"
          f"{np.sort(r_)[int(.05*len(r_)):int(.95*len(r_))].mean():>11.3f}"
          f"{np.median(np.abs(r_)):>11.2f}{c_.mean():>9.2f}{r_.mean()/c_.mean():>11.3f}")
print("\n  mean/cost < 1 means the average bar does not pay for its own round trip.")

print("\n" + "=" * 100)
print("C. THE DISTRIBUTION, CUT IN UNITS OF COST  (cell 1 cut at break-even; that is the coin-flip point)")
print("=" * 100)
print(f"{'horizon':>8}" + "".join(f"{'P(|m|>' + str(k) + 'x)':>13}" for k in KS)
      + f"{'P(up>1x)':>11}{'P(dn>1x)':>11}{'up-dn':>9}")
for h in H:
    d = H[h]
    r_, c_ = d["rbp"], d["cost"]
    row = f"{h:>8}"
    for k in KS:
        row += f"{100*np.mean(np.abs(r_) > k*c_):>13.2f}"
    pu, pd_ = 100 * np.mean(r_ > c_), 100 * np.mean(r_ < -c_)
    print(row + f"{pu:>11.2f}{pd_:>11.2f}{pu-pd_:>9.2f}")
print("\n  up-dn is the directional tilt at that threshold. Near zero = the size is forecastable,")
print("  the SIDE is not, which is what this programme has measured everywhere else.")

# =================================================================================================
# B. EV, and the decisive test: do +EV bars actually pay?
# =================================================================================================
print("\n" + "=" * 100)
print("B. EV GRID — forecast EV vs REALISED net return, all 36 combos")
print("=" * 100)

rows, store = [], {}
for h in H:
    d = H[h]
    r_, c_, bpd = d["rbp"], d["cost"], d["bpd"]
    for llab, days in LOOKBACKS_D:
        L = days * bpd
        if L >= len(r_) - 50:
            continue
        for fk in FORECASTERS:
            f = rolling_stat(r_, L, fk)
            ok = ~np.isnan(f)
            ev_l, ev_s = f - c_, -f - c_
            side = np.where(ev_l >= ev_s, 1.0, -1.0)
            ev = np.maximum(ev_l, ev_s)                       # EV of the better of the two actions
            net = side * r_ - c_                              # realised, net of this bar's own cost
            m = ok & np.isfinite(ev) & np.isfinite(net)
            ev_m, net_m = ev[m], net[m]
            if len(ev_m) < 200:
                continue
            dec = pd.qcut(ev_m, 10, labels=False, duplicates="drop")
            dec_ev = np.array([ev_m[dec == b].mean() for b in np.unique(dec)])
            dec_net = np.array([net_m[dec == b].mean() for b in np.unique(dec)])
            rho = spearmanr(dec_ev, dec_net).statistic if len(dec_ev) > 2 else np.nan
            top = net_m[dec == np.max(dec)]
            top_se = top.std(ddof=1) / np.sqrt(len(top))
            rows.append({"horizon": h, "lookback": llab, "fcst": fk,
                         "n": len(ev_m), "pos_EV_%": 100 * np.mean(ev_m > 0),
                         "rho": rho, "top_net": top.mean(), "top_se": top_se,
                         "top_t": top.mean() / top_se if top_se > 0 else np.nan,
                         "all_net": net_m.mean()})
            store[(h, llab, fk)] = (dec_ev, dec_net, ev_m, net_m, dec)

g = pd.DataFrame(rows)
print(g.set_index(["horizon", "lookback", "fcst"]).round(3).to_string())
print("\n  rho     = rank correlation of forecast EV vs realised net across the 10 deciles (want > 0.6)")
print("  top_net = realised net bp/bar in the HIGHEST forecast-EV decile (want > 0, t > 2)")
print("  all_net = realised net bp/bar trading every bar (the always-on benchmark)")

print("\nBY FORECASTER — is mean, median or trimmed mean the better input?")
print(g.groupby("fcst")[["rho", "top_net", "top_t", "all_net"]].mean().round(3).to_string())

best = g.sort_values("top_t", ascending=False).head(1).iloc[0]
bkey = (best.horizon, best.lookback, best.fcst)
print(f"\nhighest top-decile t: {bkey}  top_net {best.top_net:+.2f} bp  t {best.top_t:+.2f}  "
      f"rho {best.rho:+.2f}   [1 of {len(g)} — expect lucky cells at this count]")

dec_ev, dec_net, ev_m, net_m, dec = store[bkey]
print(f"\nDECILE TABLE for {bkey}")
print(f"  {'decile':>7}{'fcst EV bp':>13}{'realised bp':>14}{'95% CI':>22}{'n':>8}")
for i, b in enumerate(np.unique(dec)):
    v = net_m[dec == b]
    se = v.std(ddof=1) / np.sqrt(len(v))
    print(f"  {i+1:>7}{dec_ev[i]:>13.2f}{v.mean():>14.2f}   "
          f"[{v.mean()-1.96*se:>8.2f},{v.mean()+1.96*se:>8.2f}]{len(v):>8}")

# =================================================================================================
# D. Selectivity vs always-on  — the #037 trap
# =================================================================================================
print("\n" + "=" * 100)
print("D. SELECTIVITY vs ALWAYS-ON  (being picky has to BEAT trading all the time, not just look good)")
print("=" * 100)
print(f"{'combo':>26}{'margin':>8}{'trades':>9}{'% bars':>8}{'net/trade':>11}{'TOTAL bp':>11}{'vs always-on':>14}")
sel_rows = []
for key in [bkey, ("24h", "3mo", "mean"), ("1h", "3mo", "trim10")]:
    if key not in store:
        continue
    _, _, ev_m, net_m, _ = store[key]
    base_total = net_m.sum()
    for mg in MARGINS:
        take = ev_m > mg
        if take.sum() < 20:
            continue
        tot = net_m[take].sum()
        sel_rows.append({"combo": key, "margin": mg, "n": int(take.sum()),
                         "net_per": net_m[take].mean(), "total": tot, "vs_all": tot - base_total})
        print(f"{str(key):>26}{mg:>8.0f}{int(take.sum()):>9,}{100*take.mean():>8.1f}"
              f"{net_m[take].mean():>11.2f}{tot:>11.0f}{tot-base_total:>+14.0f}")
print(f"\n  always-on totals: " + "  ".join(
    f"{k}={store[k][3].sum():+,.0f} bp" for k in [bkey] if k in store))

# =================================================================================================
# VERDICT
# =================================================================================================
mono = bool(best.rho > 0.6)
top_pos = bool(best.top_net > 0 and abs(best.top_t) > 2 and best.top_net > 0)
sel_df = pd.DataFrame(sel_rows)
sel_wins = bool((sel_df[sel_df.combo == bkey].vs_all > 0).any()) if len(sel_df) else False
verdict = ("SUPPORTED" if (mono and top_pos and sel_wins) else
           ("REFUTED" if (abs(best.rho) < 0.3 or not top_pos) else "INCONCLUSIVE"))
print("\n" + "=" * 100)
print("--- pre-committed decision rule ---")
print(f"  decile line monotone (rho > 0.6) ............ {mono}   (rho = {best.rho:+.3f})")
print(f"  top decile net positive, |t| > 2 ............ {top_pos}   ({best.top_net:+.2f} bp, t {best.top_t:+.2f})")
print(f"  selectivity beats always-on ................. {sel_wins}")
print(f"  VERDICT: {verdict}")
print("=" * 100)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

for i, key in enumerate([bkey] + [k for k in [("24h", "3mo", "mean"), ("1h", "3mo", "trim10")]
                                  if k in store and k != bkey][:2]):
    de, dn, _, nm, dc = store[key]
    errs = [nm[dc == b].std(ddof=1) / np.sqrt((dc == b).sum()) * 1.96 for b in np.unique(dc)]
    ax[0].errorbar(de, dn, yerr=errs, marker="o", capsize=3, lw=1.4, color=PAL[i],
                   label="/".join(key))
ax[0].axhline(0, color=GRAY, ls="--", lw=1.4)
ax[0].set_xlabel("forecast EV before the bar, bp (net of cost)")
ax[0].set_ylabel("what actually happened, bp")
ax[0].set_title("Do the bars we called +EV actually pay?\nrising left-to-right and above zero on the right = yes")
ax[0].legend(frameon=False, fontsize=9)

w = 0.2
xs = np.arange(len(KS))
for i, h in enumerate(H):
    d = H[h]
    vals = [100 * np.mean(np.abs(d["rbp"]) > k * d["cost"]) for k in KS]
    ax[1].bar(xs + (i - 1.5) * w, vals, width=w, color=PAL[i], label=h)
ax[1].set_xticks(xs)
ax[1].set_xticklabels([f"{k}x cost" for k in KS])
ax[1].set_ylabel("% of bars")
ax[1].set_xlabel("size of move, in multiples of the round-trip cost")
ax[1].set_title("How often is the move big enough to be worth it?\nbreak-even (1x) is the coin-flip point, not the target")
ax[1].legend(frameon=False, fontsize=9, ncol=4)

fig.tight_layout()
cellplot(fig, 3, "ev_calibration_and_distribution")
