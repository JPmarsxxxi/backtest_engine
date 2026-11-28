# =================================================================================================
# x100 CELL 11 — IS lam_star LABELLING THE WRONG THING?
#
# Cell 10 labelled "which lambda was best" by SMALLEST ONE-STEP-AHEAD FORECAST ERROR over the next
# 200 bars, and got: short memory wins 84.7% of the time on real, stable TRAIN.
#
# That contradicts everything else in the arc. Cell 6 (likelihood weights), cell 8 (P&L weights) and
# the original sweep all chose LONG memory on the same data. Both cannot be right.
#
# THE HYPOTHESIS. Forecast error and money are different objectives. A short memory chases recent
# noise, which makes its next-step prediction closer on average while its DIRECTIONAL CALLS get
# worse. If so, cell 10 was fitting toward a definition of "best lambda" we do not consume — the
# same class of error as cell 7's finding that likelihood awards 96% of its weight on the variance
# term, which the directional decision never uses.
#
# THE TEST. Label the same bars twice, from the same filter bank, over the same forward window:
#   lam_star_ERR   argmin over k of mean |forecast error| in the next K bars
#   lam_star_PNL   argmax over k of mean sign(forecast) * realised return in the next K bars
# Then measure how often they name the same lambda, and which lambda each prefers overall.
#
#   they AGREE          -> cell 10's label was fine; its failure was the basis functions, full stop
#   they DISAGREE       -> cell 10 optimised the wrong target and its R^2 0.0165 is not the whole
#                          story; the idea deserves a re-run against the P&L label
#
# Alignment note: the forecast made at bar i-HF is judged by the return realised at bar i, so error
# and P&L are indexed on the SAME bar and are directly comparable. No new parameters. TRAIN only.
# =================================================================================================
YK, EK, ZS, RR = filter_bank(_fz, _lg, LAMS7)
n11, K11 = len(RR), len(LAMS7)

# per-bar, per-filter: the miss, and the money the same forecast made
err = np.abs(EK)                                        # |realised - forecast|, closing at bar i
pnl = np.full((n11, K11), np.nan)
for k in range(K11):
    fc = np.r_[np.full(HF6, np.nan), YK[:-HF6, k]]      # forecast made HF bars earlier
    pnl[:, k] = np.sign(fc) * RR                        # its realised directional P&L, bp

print("=" * 112)
print("THE TWO OBJECTIVES, per filter, over all of TRAIN")
print("=" * 112)
print(f"{'lambda':>9}{'memory':>10}{'mean |error| bp':>18}{'mean P&L bp':>14}"
      f"{'hit rate':>11}{'best by error':>15}{'best by P&L':>13}")
me = np.array([np.nanmean(err[:, k]) for k in range(K11)])
mp = np.array([np.nanmean(pnl[:, k]) for k in range(K11)])
hr = np.array([np.nanmean(pnl[:, k] > 0) for k in range(K11)])
for k, lam in enumerate(LAMS7):
    mem = "inf" if lam >= 1 else f"~{1/(1-lam):.0f}"
    print(f"{lam:>9.3f}{mem:>10}{me[k]:>18.2f}{mp[k]:>14.3f}{100*hr[k]:>10.2f}%"
          f"{'<--' if k == int(np.argmin(me)) else '':>15}{'<--' if k == int(np.argmax(mp)) else '':>13}")
print(f"\n  smallest error -> lambda {LAMS7[int(np.argmin(me))]}"
      f"   |   most money -> lambda {LAMS7[int(np.argmax(mp))]}")
print(f"  {'THE TWO OBJECTIVES DISAGREE' if np.argmin(me) != np.argmax(mp) else 'they agree'}")

# --- per-bar labels over the same forward window --------------------------------------------------
lab_e = np.full(n11, np.nan)
lab_p = np.full(n11, np.nan)
for i in range(n11 - K_LAB):
    we, wp = err[i:i + K_LAB], pnl[i:i + K_LAB]
    if np.isfinite(we).sum() > K_LAB * 0.5 * K11:
        lab_e[i] = LAMS7[int(np.nanargmin(np.nanmean(we, axis=0)))]
    if np.isfinite(wp).sum() > K_LAB * 0.5 * K11:
        lab_p[i] = LAMS7[int(np.nanargmax(np.nanmean(wp, axis=0)))]
ok11 = np.isfinite(lab_e) & np.isfinite(lab_p)

print("\n" + "=" * 112)
print(f"THE LABELS, bar by bar   (K = {K_LAB} bars forward, n = {ok11.sum():,})")
print("=" * 112)
print(f"  the two labels name the SAME lambda on {100*np.mean(lab_e[ok11] == lab_p[ok11]):.1f}% of bars")
print(f"\n{'lambda':>9}{'chosen by ERROR':>18}{'chosen by P&L':>16}")
for lam in LAMS7:
    print(f"{lam:>9.3f}{100*np.mean(lab_e[ok11] == lam):>17.1f}%{100*np.mean(lab_p[ok11] == lam):>15.1f}%")
print(f"\n  'use SHORT memory (<1.0)':   by error {100*np.mean(lab_e[ok11] < 1.0):.1f}%"
      f"   |   by P&L {100*np.mean(lab_p[ok11] < 1.0):.1f}%")

# --- does the P&L label reconcile with cells 6 and 8? ------------------------------------------------
print("\n" + "=" * 112)
print("--- verdict ---")
disagree = np.argmin(me) != np.argmax(mp)
pl_long = np.mean(lab_p[ok11] == 1.0) > np.mean(lab_e[ok11] == 1.0)
print(f"  aggregate objectives disagree ......... {disagree}")
print(f"  P&L label favours LONG memory more than the error label does ... {pl_long}")
if disagree or pl_long:
    print("  -> cell 10 optimised a target we do not consume. Its R^2 0.0165 says the basis functions")
    print("     do not predict the ERROR-optimal lambda; it says nothing yet about the P&L-optimal one.")
    print("     The idea is not tested. A re-run against lam_star_PNL is the honest version.")
else:
    print("  -> the labels agree. Cell 10's failure was the basis functions, and the idea IS tested:")
    print("     these five state variables carry no information about which memory to use.")
print("  TRAIN only. No new parameters. VAL closed.")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))
xx = np.arange(K11)
a2 = ax[0].twinx()
ax[0].bar(xx - 0.2, me, width=0.4, color=GRAY, label="mean |error|, bp (left)")
a2.bar(xx + 0.2, mp, width=0.4, color=PAL[0], label="mean P&L, bp (right)")
ax[0].set_xticks(xx); ax[0].set_xticklabels([str(l) for l in LAMS7])
ax[0].set_xlabel("lambda"); ax[0].set_ylabel("mean |error|, bp"); a2.set_ylabel("mean P&L, bp")
ax[0].set_title("Two objectives, same filters\nsmallest error and most money need not be the same filter")
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
a2.legend(frameon=False, fontsize=8, loc="upper right")

w2 = 0.35
ax[1].bar(xx - w2/2, [100*np.mean(lab_e[ok11] == l) for l in LAMS7], width=w2,
          color=GRAY, label="label by ERROR")
ax[1].bar(xx + w2/2, [100*np.mean(lab_p[ok11] == l) for l in LAMS7], width=w2,
          color=PAL[0], label="label by P&L")
ax[1].set_xticks(xx); ax[1].set_xticklabels([str(l) for l in LAMS7])
ax[1].set_xlabel("lambda"); ax[1].set_ylabel("% of bars this lambda is 'best'")
ax[1].set_title(f"What cell 10 was fitting toward\nthe two labels agree on "
                f"{100*np.mean(lab_e[ok11] == lab_p[ok11]):.0f}% of bars")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 11, "label_target_check")
