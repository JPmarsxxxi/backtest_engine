# =================================================================================================
# x100 CELL 14 — THE LAMBDA REGRESSION, ON THE ONE FEATURE THAT ACTUALLY CORRELATES.
#
# Cell 13 threw 16 candidates at the P&L-optimal lambda. Exactly one cleared |rho| 0.10:
#
#     resid_ac_NONOVER   rho -0.2657   (t ~ -9.9)     residual autocorrelation, NON-OVERLAPPING
#     resid_ac_OVERLAP   rho -0.0950                  the same quantity, sampled every bar
#     DRIFT_over_NOISE   rho +0.0300   (t  1.08)      the state-space quantity I argued for
#
# Two corrections that produced this cell:
#   1. The feature was never empty — I sampled it wrong. Residuals from overlapping 12h windows are
#      mechanically autocorrelated at (k-1)/k = 0.917; the measured 0.9055 was the ruler, not the
#      model. Reading every HF-th bar removes the overlap and the correlation triples.
#   2. The theory-derived candidate I spent three turns advocating is worthless here (+0.030).
#      Intuition right, derivation wrong — the opposite of what I claimed.
#
# THE FIT. One basis function plus an intercept. Not five, not six.
#     lambda_t = a0 + a1 * resid_ac_NONOVER(t)
# Sign expectation, stated before the numbers: a1 should be NEGATIVE. More patterned mistakes means
# the belief has gone stale, which means forget faster. Cell 13's rho is negative, so a positive a1
# here would mean I have wired something backwards.
#
# THE TEST that cells 10 and 12 both failed: a held-out synthetic break neither fit has seen. Does
# lambda actually DROP after it?
#     cell 10 (error label, 5 features):  no reaction at any window
#     cell 12 (P&L label, 5 features):    lambda drifted UP after the break
#     cell 6 single filters:  lam=1.0 NEVER, lam=0.999 641 bars, lam=0.995 422, lam=0.99 31
#     cell 8 gated mixture:   425-442 bars (18 days)
#
# PIT unchanged: label at bar j needs j+K_LAB, fit uses labels to t-K_LAB only. Non-overlapping
# observations throughout. TRAIN + synthetic only. VAL closed (SPLITS.md #1, #2).
# =================================================================================================
def ac_nonoverlap(ebar, n, hf=HF6, win=300):
    """Lag-1 autocorrelation of residuals sampled every hf-th bar, so the mechanical
    overlap component (k-1)/k vanishes. Rolling over `win` non-overlapping observations."""
    e = pd.Series(np.where(np.arange(n) % hf == 0, ebar, np.nan)).ffill()
    return e.rolling(hf * win, min_periods=hf * (win // 3)).apply(
        lambda v: np.corrcoef(v[::hf][:-1], v[::hf][1:])[0, 1]
        if np.isfinite(v[::hf]).all() and len(v[::hf]) > 3 else np.nan, raw=True).values


def basis1_and_label(x, lg, lams, k_lab=K_LAB, hf=HF6):
    """ONE basis function (+ intercept) and the P&L-optimal lambda."""
    n = len(x)
    yk, ek, zs, rr = filter_bank(x, lg, lams, hf)
    K = len(lams)
    ac = ac_nonoverlap(np.nanmean(ek, axis=1), n, hf)
    M = np.column_stack([np.ones(n), ac])

    pnl_k = np.full((n, K), np.nan)
    for k in range(K):
        pnl_k[:, k] = np.sign(np.r_[np.full(hf, np.nan), yk[:-hf, k]]) * rr
    lam_star = np.full(n, np.nan)
    for i in range(n - k_lab):
        w = pnl_k[i:i + k_lab]
        if np.isfinite(w).sum() > k_lab * 0.5 * K:
            lam_star[i] = lams[int(np.nanargmax(np.nanmean(w, axis=0)))]
    valid = np.isfinite(M).all(axis=1) & np.isfinite(lam_star) & (np.arange(n) % hf == 0)
    return M, lam_star, valid


print("=" * 106)
print("FIT — one basis function, non-overlapping observations")
print("=" * 106)
Xf, Yf = [], []
for c, xa in enumerate(augment(_fz, np.random.default_rng(11))):
    M, ls, ok = basis1_and_label(xa, _lg, LAMS7)
    Xf.append(M[ok]); Yf.append(ls[ok])
    print(f"  copy {c} {'(REAL TRAIN)' if c == 0 else '(synthetic)':>14}   rows {ok.sum():>6,}"
          f"   lam*<1.0 on {100*np.mean(ls[ok] < 1.0):>5.1f}%")
XF = np.vstack(Xf); YF = np.concatenate(Yf)

reg_real1 = np.linalg.lstsq(Xf[0], Yf[0], rcond=None)[0]
reg_aug1 = np.linalg.lstsq(XF, YF, rcond=None)[0]
print(f"\n{'fit':>12}{'intercept':>13}{'a1 (resid_ac)':>16}{'R^2':>9}"
      f"{'lambda range':>22}{'spread':>10}")
for lbl, X_, Y_, rg in [("real only", Xf[0], Yf[0], reg_real1), ("augmented", XF, YF, reg_aug1)]:
    p_ = X_ @ rg
    print(f"{lbl:>12}{rg[0]:>13.5f}{rg[1]:>16.5f}"
          f"{1 - np.var(Y_ - p_)/np.var(Y_):>9.4f}"
          f"{f'{p_.min():.4f} -> {p_.max():.4f}':>22}{p_.max()-p_.min():>10.5f}")
print(f"\n  sign of a1: {'NEGATIVE as predicted — patterned mistakes -> forget faster' if reg_aug1[1] < 0 else 'POSITIVE — contradicts cell 13, something is wired backwards'}")
print(f"  cells 10/12 for comparison: R^2 0.0165 (5 feats, error label), 0.0099 (5 feats, P&L label)")

# =================================================================================================
print("\n" + "=" * 106)
print("HELD-OUT BREAK — the test cells 10 and 12 both failed")
print("=" * 106)
x_h3 = _fz.copy()
flip3 = int(len(x_h3) * 0.60)
x_h3[flip3:] = -x_h3[flip3:]
M_h3, ls_h3, ok_h3 = basis1_and_label(x_h3, _lg, LAMS7)

print(f"{'fit':>12}{'pre-break':>12}{'+200':>10}{'+500':>10}{'+1000':>10}{'+2000':>10}"
      f"{'reacts?':>10}{'first drop':>13}")
for lbl, rg in [("real only", reg_real1), ("augmented", reg_aug1)]:
    lam_h3 = np.clip(M_h3 @ rg, LAM_LO, LAM_HI)
    lam_h3 = np.where(np.isfinite(M_h3[:, 1]), lam_h3, np.nan)
    pre3 = np.nanmean(lam_h3[max(0, flip3 - 2000):flip3])
    segs = [np.nanmean(lam_h3[flip3:flip3 + w]) for w in [200, 500, 1000, 2000]]
    reacts = all(np.isfinite(s) and s < pre3 - 1e-4 for s in segs)
    post = lam_h3[flip3:]
    dd = np.where(np.isfinite(post) & (post < pre3 - 1e-3))[0]
    first = f"{dd[0]:,} bars" if len(dd) else "never"
    print(f"{lbl:>12}{pre3:>12.5f}" + "".join(f"{s:>10.5f}" for s in segs)
          + f"{'YES' if reacts else 'no':>10}{first:>13}")

print(f"\n  reference — cell 10 (error label, 5 feats): no reaction at any window")
print(f"  reference — cell 12 (P&L label, 5 feats):   lambda drifted UP after the break")
print(f"  reference — cell 8 gated mixture:           425-442 bars (18 days)")
print(f"  reference — single filters: lam=1.0 NEVER, 0.999 641, 0.995 422, 0.99 31 bars")
print(f"  evidence floor (cell: IC 0.09, shift 0.176): ~129 observations = ~65 days.")
print(f"  Anything materially faster than that is reacting to noise, not to evidence.")

r2a1 = 1 - np.var(YF - XF @ reg_aug1) / np.var(YF)
lam_fin = np.clip(M_h3 @ reg_aug1, LAM_LO, LAM_HI)
pre_f = np.nanmean(lam_fin[max(0, flip3 - 2000):flip3])
post_f = np.nanmean(lam_fin[flip3:flip3 + 2000])
print("\n" + "=" * 106)
print("--- verdict ---")
print(f"  R^2 (augmented) ........ {r2a1:.4f}   vs 0.0099 with five guessed features")
print(f"  lambda before break .... {pre_f:.5f}")
print(f"  lambda after  break .... {post_f:.5f}   ({'DROPS' if post_f < pre_f else 'does not drop'})")
print("  TRAIN + synthetic only. VAL closed. Any real test is TEST, pre-registered.")
print("=" * 106)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
m_ok = np.isfinite(XF[:, 1])
ax[0].scatter(XF[m_ok, 1][::20], YF[m_ok][::20] + np.random.normal(0, 0.0004, m_ok.sum() // 20 + (1 if m_ok.sum() % 20 else 0))[:len(YF[m_ok][::20])],
              s=6, alpha=.25, color=PAL[0])
xs = np.linspace(np.nanpercentile(XF[:, 1], 1), np.nanpercentile(XF[:, 1], 99), 50)
ax[0].plot(xs, reg_aug1[0] + reg_aug1[1] * xs, color=PAL[5], lw=2.4, label="fitted line")
ax[0].set_xlabel("residual autocorrelation (non-overlapping)")
ax[0].set_ylabel("lambda that actually paid best  (jittered)")
ax[0].set_title(f"The one basis function that correlates\nslope {reg_aug1[1]:+.4f}, R^2 {r2a1:.4f}")
ax[0].legend(frameon=False, fontsize=9)

lam_p = np.clip(M_h3 @ reg_aug1, LAM_LO, LAM_HI)
lam_p = np.where(np.isfinite(M_h3[:, 1]), lam_p, np.nan)
ax[1].plot(np.arange(len(lam_p) - flip3) / 24.0, lam_p[flip3:], lw=1.4, color=PAL[0],
           label="lambda_t (augmented fit)")
ax[1].axhline(pre_f, color=GRAY, ls="--", lw=1.4, label=f"pre-break mean {pre_f:.4f}")
ax[1].axvline(0, color=PAL[5], ls="--", lw=1.6, label="break")
ax[1].set_xlabel("days since the break")
ax[1].set_ylabel("lambda chosen")
ax[1].set_title("Does memory shorten at a break it never saw?\ncells 10 and 12 stayed flat here")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 14, "lambda_regression_one_feature")
