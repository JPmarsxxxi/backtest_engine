# =================================================================================================
# x100 CELL 12 — THE LAMBDA REGRESSION, RE-RUN AGAINST THE P&L LABEL.
#
# Cell 10 fitted lambda_t = f(state_t) with lam_star = "which lambda had the smallest FORECAST
# ERROR over the next 200 bars". R^2 0.0165, and the fitted lambda never moved at a break.
#
# Cell 11 showed that label is the wrong target:
#     smallest error -> lambda 0.99   (hit rate 47.89%, mean P&L  6.35 bp)
#     most money     -> lambda 1.00   (hit rate 50.70%, mean P&L 19.26 bp)
#     the two labels name the same lambda on only 34.3% of bars
# A short memory chases recent noise: that pulls its PREDICTION nearer the outcome and its SIGN
# further from it. Cell 10 was fitting toward the half of the forecast the decision never consumes —
# the same error as cell 7 (96% of likelihood weight awarded on the variance term).
#
# THIS CELL. Identical machinery, identical basis functions, one change:
#     lam_star = argmax over k of mean sign(forecast) * realised return over the next K bars
#
# WHAT ALSO HAS TO BE RE-ASKED. Cell 10's augmentation rationale was built on the error label saying
# "short memory" 84.7% of the time on real TRAIN. Under the P&L label that is 48.9%, so the claim
# that synthetic flips are what teach short memory has to be re-measured, not inherited. Both the
# real-only and augmented fits are reported below.
#
# HONEST PRIOR, recorded before the numbers: cell 11 shows the P&L label picks lambda=1.0 on 51.1%
# of bars on a STABLE sample. If the basis functions carry nothing, this regression will land near
# a constant 1.0 — which is the original failure, reached by a fourth route. A high R^2 here would
# be the surprise, not the default.
#
# PIT unchanged: the label at bar j needs j+K, so the fit uses labels to t-K only. TRAIN + synthetic.
# VAL closed (SPLITS.md #1, #2).
# =================================================================================================
def basis_and_label_pnl(x, lg, lams, k_lab=K_LAB, hf=HF6):
    """Cell 10's basis, but lam_star is the MONEY-optimal lambda, not the error-optimal one."""
    n = len(x)
    yk, ek, zs, rr = filter_bank(x, lg, lams, hf)
    K = len(lams)

    disagree = np.nanstd(yk, axis=1) / np.maximum(np.nanmean(np.abs(yk), axis=1), 1e-6)
    ebar = np.nanmean(ek, axis=1)
    ac = pd.Series(ebar).rolling(500, min_periods=200).apply(
        lambda v: np.corrcoef(v[:-1], v[1:])[0, 1] if np.isfinite(v).all() else np.nan,
        raw=True).values
    zbar = np.nanmean(zs, axis=1)
    calib = pd.Series(zbar).rolling(1000, min_periods=300).mean().values - 0.798
    lgs = pd.Series(lg)
    vratio = (lgs.diff().rolling(24).std() / lgs.diff().rolling(24 * 30).std()).values
    M = np.column_stack([np.ones(n), disagree, ac, calib, zbar, vratio])

    pnl_k = np.full((n, K), np.nan)                     # <-- THE CHANGE
    for k in range(K):
        fc = np.r_[np.full(hf, np.nan), yk[:-hf, k]]     # forecast made hf bars earlier
        pnl_k[:, k] = np.sign(fc) * rr                   # its realised directional P&L
    lam_star = np.full(n, np.nan)
    for i in range(n - k_lab):
        w = pnl_k[i:i + k_lab]
        if np.isfinite(w).sum() > k_lab * 0.5 * K:
            lam_star[i] = lams[int(np.nanargmax(np.nanmean(w, axis=0)))]
    valid = np.isfinite(M).all(axis=1) & np.isfinite(lam_star)
    return M, lam_star, valid


print("=" * 112)
print("TEACHING SET — P&L label.  Does augmentation still change the lesson?")
print("=" * 112)
Xr, Yr = [], []
for c, xa in enumerate(augment(_fz, np.random.default_rng(11))):
    M, ls, ok = basis_and_label_pnl(xa, _lg, LAMS7)
    Xr.append(M[ok]); Yr.append(ls[ok])
    print(f"  copy {c} {'(REAL TRAIN)' if c == 0 else '(synthetic flips)':>20}  "
          f"rows {ok.sum():>7,}   lam_star<1.0 on {100*np.mean(ls[ok] < 1.0):>5.1f}%   "
          f"lam_star=1.0 on {100*np.mean(ls[ok] == 1.0):>5.1f}%")
XR = np.vstack(Xr); YR = np.concatenate(Yr)
print(f"\n  real TRAIN only ... short memory on {100*np.mean(Yr[0] < 1.0):.1f}% of bars"
      f"   (cell 10's ERROR label said 84.7%)")
print(f"  augmented ......... short memory on {100*np.mean(YR < 1.0):.1f}%")

# --- fit both, so the augmentation claim is measured rather than inherited ---------------------------
reg_real = np.linalg.lstsq(Xr[0], Yr[0], rcond=None)[0]
reg_aug = np.linalg.lstsq(XR, YR, rcond=None)[0]
print("\n" + "=" * 112)
print("THE FITTED FUNCTIONS — real-TRAIN-only vs augmented")
print("=" * 112)
print(f"{'basis':>20}{'real only':>14}{'augmented':>14}{'reading (augmented)':>34}")
for nm, a_r, a_a in zip(NAMES, reg_real, reg_aug):
    rd = ("" if nm == "intercept" else
          "higher -> FORGET FASTER" if a_a < 0 else "higher -> remember longer")
    print(f"{nm:>20}{a_r:>14.6f}{a_a:>14.6f}{rd:>34}")
for lbl, X_, Y_, rg in [("real only", Xr[0], Yr[0], reg_real), ("augmented", XR, YR, reg_aug)]:
    p_ = X_ @ rg
    print(f"\n  {lbl:>10}:  R^2 {1 - np.var(Y_ - p_)/np.var(Y_):.4f}"
          f"   fitted lambda {p_.min():.4f} -> {p_.max():.4f}   spread {p_.max()-p_.min():.5f}")

# --- held-out break, the only test that matters ------------------------------------------------------
print("\n" + "=" * 112)
print("HELD-OUT FLIP — a break neither fit was trained on")
print("=" * 112)
x_h2 = _fz.copy()
flip2 = int(len(x_h2) * 0.60)
x_h2[flip2:] = -x_h2[flip2:]
M_h2, ls_h2, ok_h2 = basis_and_label_pnl(x_h2, _lg, LAMS7)
print(f"{'fit':>12}{'pre-break':>12}{'+200':>10}{'+500':>10}{'+1000':>11}{'+2000':>11}{'reacts?':>10}")
for lbl, rg in [("real only", reg_real), ("augmented", reg_aug)]:
    lam_h2 = np.clip(M_h2 @ rg, LAM_LO, LAM_HI)
    pre2 = np.nanmean(lam_h2[max(0, flip2 - 1000):flip2])
    segs = [np.nanmean(lam_h2[flip2:flip2 + w]) for w in [200, 500, 1000, 2000]]
    reacts = all(np.isfinite(s) and s < pre2 - 1e-4 for s in segs)
    print(f"{lbl:>12}{pre2:>12.5f}" + "".join(f"{s:>10.5f}" if w != 1000 else f"{s:>11.5f}"
          for s, w in zip(segs, [200, 500, 1000, 2000]))
          + f"{'YES' if reacts else 'no':>10}")

print("\n  reference — cell 6 single filters: lam=1.0 NEVER, lam=0.999 641, lam=0.995 422, lam=0.99 31")
print("  reference — cell 8 gated mixture:  425-442 bars (18 days)")
print("  reference — cell 10 (error label):  no reaction at any window")

print("\n" + "=" * 112)
print("--- verdict ---")
r2a = 1 - np.var(YR - XR @ reg_aug) / np.var(YR)
spread_a = (XR @ reg_aug).max() - (XR @ reg_aug).min()
print(f"  augmented R^2 ......... {r2a:.4f}")
print(f"  fitted lambda spread .. {spread_a:.5f}  (a constant would be 0)")
if r2a < 0.05 or spread_a < 0.002:
    print("  -> the basis functions carry essentially nothing about the P&L-optimal lambda either.")
    print("     With the label now correct, this DOES test the idea: these five state variables do")
    print("     not tell you which memory to use. A different state vector, not a different label.")
else:
    print("  -> the label change moved it. The idea is live and worth pushing further.")
print("  TRAIN + synthetic only. VAL closed. Any real test is TEST, pre-registered.")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
xx = np.arange(1, len(reg_aug))
ax[0].bar(xx - 0.2, reg_real[1:], width=0.4, color=GRAY, label="fitted on real TRAIN only")
ax[0].bar(xx + 0.2, reg_aug[1:], width=0.4, color=PAL[0], label="fitted on augmented set")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx); ax[0].set_xticklabels(NAMES[1:], fontsize=7.5, rotation=20, ha="right")
ax[0].set_ylabel("coefficient on lambda")
ax[0].set_title("P&L label — what state says 'shorten the memory'?\nnegative = forget faster")
ax[0].legend(frameon=False, fontsize=8)

for lbl, rg, col in [("real only", reg_real, GRAY), ("augmented", reg_aug, PAL[0])]:
    lam_h2 = np.clip(M_h2 @ rg, LAM_LO, LAM_HI)
    ax[1].plot(np.arange(len(lam_h2) - flip2) / 24.0, lam_h2[flip2:], lw=1.4, color=col, label=lbl)
ax[1].axvline(0, color=PAL[5], ls="--", lw=1.6, label="break")
ax[1].set_xlabel("days since the break")
ax[1].set_ylabel("lambda chosen by the regression")
ax[1].set_title("Does it shorten memory now the label is right?\nflat = the state vector, not the label, is the problem")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 12, "lambda_regression_pnl")
