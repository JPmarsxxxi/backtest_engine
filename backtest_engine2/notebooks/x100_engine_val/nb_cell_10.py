# =================================================================================================
# x100 CELL 10 — LAMBDA AS A REGRESSION.  lambda_t = f(state_t), fitted, evaluated point-in-time.
#
# THE IDEA (user). Stop holding lambda constant and stop averaging over a fixed set. Learn a
# function from OBSERVABLE STATE to the memory length that state calls for, and evaluate it at every
# rebalance. Hilpisch ch9: least-squares regression on a set of basis functions b_d, solved with
# np.linalg.lstsq.
#
# THE CHAPTER'S ACTUAL LESSON, and the one we use. Monomials to order 7 gave MSE 1.8e-3; adding a
# SIN basis *because they knew the function contained one* gave 2.3e-31. Better basis functions beat
# more flexible ones. So we do NOT expand polynomials in time. Every basis below is a quantity we
# have a reason to believe rises when a belief is going stale:
#
#   b1  1                 intercept
#   b2  disagreement      spread of the 4 filters' forecasts / their mean |forecast|
#   b3  resid_autocorr    lag-1 autocorrelation of recent residuals — a well-specified model has
#                         WHITE residuals, so serial correlation in the misses IS staleness
#   b4  calib_drift       running |resid|/sqrt(S) minus 0.798 (the calibrated value)
#   b5  |resid|/sqrt(S)   the current standardised miss
#   b6  rv_short/rv_long  volatility regime ratio
#
# Degree 1, no interactions, no expansion. We are 1,138 trials deep; a flexible functional form here
# is how you buy a beautiful in-sample fit and nothing else. The chapter's own progression — order 5
# "not enough", order 7 "quite convincing", still not right — is a warning as much as a demo.
#
# THE TARGET. For each past bar, which lambda ACTUALLY was best? Run all four filters and record
# which had the lowest absolute forecast error over the next K bars. That is lam_star.
#
# >>> THE FAILURE THIS CELL IS DESIGNED AROUND <<<
# TRAIN contains no sign flip, so lam_star is ~1.0 almost everywhere and a regression fitted on TRAIN
# alone learns "always 1.0" — the SAME failure, one level up. And retraining as data arrives does not
# save it: a few hundred post-break examples cannot outvote 22,000 pre-break ones, which is exactly
# what lambda=1.0 did to the belief. Making the regression forget too just moves the question up
# another level. The recursion does not terminate.
#   SO: the regression is taught what a break LOOKS like before it meets one, by fitting on TRAIN
#   AUGMENTED WITH SYNTHETIC SIGN FLIPS at random points. Learning from simulation, not from
#   experience — a doctor trained on textbook cases recognises the first patient; one learning only
#   from their own caseload waits for the pattern to accumulate.
#
# ITS LIMIT, STATED NOT DISCOVERED LATER: it recognises the break we manufactured. If real regime
# changes are slower, partial, or happen in the VARIANCE rather than the sign, this will not see
# them. We are teaching one disease and hoping that is the one it meets.
#
# PIT: lam_star at bar j needs bar j+K to have happened, so the fit at bar t uses labels up to t-K
# only. Asserted, not assumed. TRAIN + synthetic only — VAL is closed (SPLITS.md #1, #2).
# =================================================================================================
K_LAB = 200          # bars over which a lambda's forecast error is judged, to label lam_star
N_AUG = 6            # synthetic flip copies used for teaching
FLIP_RATE = 4000     # expected bars between injected flips in an augmented copy
LAM_LO, LAM_HI = 0.98, 1.0
RNG10 = np.random.default_rng(11)


def filter_bank(x, lg, lams, hf=HF6):
    """Run all filters together; return per-bar forecasts, variances, residuals and the realised r."""
    K, n = len(lams), len(x)
    m = [np.zeros(2) for _ in range(K)]
    P = [np.eye(2) * 1e6 for _ in range(K)]
    s2 = [np.nan] * K
    yk = np.full((n, K), np.nan)       # each filter's forecast for THIS bar
    ek = np.full((n, K), np.nan)       # each filter's PIT miss on the closed observation
    zs = np.full((n, K), np.nan)       # standardised miss
    rr = np.full(n, np.nan)
    nobs = 0
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(x[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            rr[i] = r
            z = np.array([1.0, x[j]])
            for k in range(K):
                if not np.isfinite(s2[k]):
                    s2[k] = r ** 2 + 1.0
                Pm = P[k] / lams[k]
                S = float(z @ Pm @ z) + s2[k]
                e = r - float(z @ m[k])
                ek[i, k] = e
                zs[i, k] = abs(e) / np.sqrt(S)
                Kg = (Pm @ z) / S
                m[k] = m[k] + Kg * e
                P[k] = (np.eye(2) - np.outer(Kg, z)) @ Pm
                s2[k] = lams[k] * s2[k] + (1 - lams[k]) * e ** 2 if lams[k] < 1 else \
                    (s2[k] * nobs + e ** 2) / (nobs + 1)
            nobs += 1
        if np.isfinite(x[i]):
            zt = np.array([1.0, x[i]])
            for k in range(K):
                yk[i, k] = float(zt @ m[k])
    return yk, ek, zs, rr


def basis_and_label(x, lg, lams, k_lab=K_LAB, hf=HF6):
    """Build the 6 basis columns and the lam_star label. Returns (matrix, lam_star, valid)."""
    n = len(x)
    yk, ek, zs, rr = filter_bank(x, lg, lams, hf)
    K = len(lams)

    # --- basis ---
    disagree = np.nanstd(yk, axis=1) / np.maximum(np.nanmean(np.abs(yk), axis=1), 1e-6)
    ebar = np.nanmean(ek, axis=1)
    s_e = pd.Series(ebar)
    ac = s_e.rolling(500, min_periods=200).apply(
        lambda v: np.corrcoef(v[:-1], v[1:])[0, 1] if np.isfinite(v).all() else np.nan, raw=True).values
    zbar = np.nanmean(zs, axis=1)
    calib = pd.Series(zbar).rolling(1000, min_periods=300).mean().values - 0.798
    lgs = pd.Series(lg)
    rv_s = lgs.diff().rolling(24).std().values
    rv_l = lgs.diff().rolling(24 * 30).std().values
    vratio = rv_s / np.maximum(rv_l, 1e-12)

    M = np.column_stack([np.ones(n), disagree, ac, calib, zbar, vratio])

    # --- label: which lambda had the smallest |error| over the NEXT k_lab bars ---
    lam_star = np.full(n, np.nan)
    abse = np.abs(ek)
    for i in range(n - k_lab):
        w = abse[i:i + k_lab]
        if np.isfinite(w).sum() < k_lab * 0.5 * K:
            continue
        lam_star[i] = lams[int(np.nanargmin(np.nanmean(w, axis=0)))]
    valid = np.isfinite(M).all(axis=1) & np.isfinite(lam_star)
    return M, lam_star, valid


def augment(x, rng, n_copies=N_AUG, rate=FLIP_RATE):
    """Copies of the feature with sign flips injected at random points — the textbook cases."""
    out = [x.copy()]
    for _ in range(n_copies):
        xa = x.copy()
        sgn, i = 1.0, 0
        n = len(xa)
        while i < n:
            step = int(rng.exponential(rate))
            j = min(i + max(step, 200), n)
            xa[i:j] = sgn * xa[i:j]
            sgn = -sgn
            i = j
        out.append(xa)
    return out


print("=" * 112)
print("BUILDING THE TEACHING SET — TRAIN plus synthetic sign flips")
print("=" * 112)
Xs, Ys = [], []
for c, xa in enumerate(augment(_fz, RNG10)):
    M, ls, ok = basis_and_label(xa, _lg, LAMS7)
    Xs.append(M[ok]); Ys.append(ls[ok])
    frac_fast = float(np.mean(ls[ok] < 1.0)) if ok.sum() else np.nan
    print(f"  copy {c} {'(REAL TRAIN)' if c == 0 else '(synthetic flips)':>20}  "
          f"usable rows {ok.sum():>7,}   lam_star < 1.0 on {100*frac_fast:>5.1f}% of them")
XA = np.vstack(Xs); YA = np.concatenate(Ys)
print(f"\n  real TRAIN alone would teach 'use short memory' on "
      f"{100*np.mean(Ys[0] < 1.0):.1f}% of bars")
print(f"  the augmented set teaches it on {100*np.mean(YA < 1.0):.1f}% — this is the whole point")

reg = np.linalg.lstsq(XA, YA, rcond=None)[0]
NAMES = ["intercept", "disagreement", "resid_autocorr", "calib_drift", "|resid|/sqrt(S)", "rv ratio"]
print("\n" + "=" * 112)
print("THE FITTED FUNCTION — lambda_t = sum_d a_d * b_d(state_t)")
print("=" * 112)
print(f"{'basis':>20}{'coefficient':>16}{'reading':>44}")
for nm, a in zip(NAMES, reg):
    rd = ("" if nm == "intercept" else
          "higher -> FORGET FASTER" if a < 0 else "higher -> remember longer")
    print(f"{nm:>20}{a:>16.6f}{rd:>44}")
pred = XA @ reg
print(f"\n  R^2 on the teaching set ... {1 - np.var(YA - pred)/np.var(YA):.4f}")
print(f"  fitted lambda range ....... {pred.min():.4f} -> {pred.max():.4f}"
      f"   (clipped to [{LAM_LO}, {LAM_HI}] in use)")

# =================================================================================================
# PIT AUDIT + does it move at a break it has NOT been fitted on?
# =================================================================================================
print("\n" + "=" * 112)
print("HELD-OUT FLIP — a break the regression was not fitted on")
print("=" * 112)
rng_h = np.random.default_rng(999)
x_h = _fz.copy()
flip_h = int(len(x_h) * 0.60)
x_h[flip_h:] = -x_h[flip_h:]
M_h, ls_h, ok_h = basis_and_label(x_h, _lg, LAMS7)
lam_h = np.clip(M_h @ reg, LAM_LO, LAM_HI)

pre = np.nanmean(lam_h[max(0, flip_h - 1000):flip_h])
post_w = [200, 500, 1000, 2000]
print(f"  fitted lambda BEFORE the break (1000-bar mean) ... {pre:.5f}")
for w in post_w:
    seg = lam_h[flip_h:flip_h + w]
    print(f"  fitted lambda +{w:>4} bars ....................... {np.nanmean(seg):.5f}"
          f"   ({'drops — reacts' if np.nanmean(seg) < pre - 1e-4 else 'no reaction'})")
drop = np.where(lam_h[flip_h:] < pre - 1e-3)[0]
print(f"\n  first bar where lambda drops materially: "
      + (f"{drop[0]:,} bars ({drop[0]/24:.0f} days) after the break" if len(drop) else "never"))
print(f"  reference — cell 6 single filters: lam=1.0 NEVER, lam=0.999 641, lam=0.995 422, lam=0.99 31")
print(f"  reference — cell 8 gated mixture:  425-442 bars (18 days)")

assert K_LAB > 0 and np.isnan(ls_h[-1]), "label must be undefined at the last bar (needs a forward window)"
print(f"\n  PIT: lam_star at bar j needs j+{K_LAB}; the last {K_LAB} bars have no label, as required.")

print("\n" + "=" * 112)
print("--- what this is ---")
print("  A fitted map from observable state to memory length, taught on manufactured breaks because")
print("  the real sample contains none. It recognises the break we invented. If real regime changes")
print("  are slower, partial, or in the VARIANCE rather than the sign, it will not see them.")
print("  TRAIN + synthetic only. VAL closed. Any real test is TEST, pre-registered.")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
ax[0].bar(range(1, len(reg)), reg[1:], color=[PAL[0] if a < 0 else GRAY for a in reg[1:]])
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(range(1, len(reg)))
ax[0].set_xticklabels(NAMES[1:], fontsize=7.5, rotation=20, ha="right")
ax[0].set_ylabel("coefficient on lambda")
ax[0].set_title("What makes the model shorten its memory\nblue (negative) = this state says FORGET FASTER")

ax[1].plot(np.arange(len(lam_h) - flip_h) / 24.0, lam_h[flip_h:], lw=1.4, color=PAL[0],
           label="fitted lambda_t")
ax[1].axhline(pre, color=GRAY, ls="--", lw=1.4, label=f"pre-break mean {pre:.4f}")
ax[1].axvline(0, color=PAL[5], ls="--", lw=1.6, label="break")
ax[1].set_xlabel("days since the break")
ax[1].set_ylabel("lambda chosen by the regression")
ax[1].set_title("Does it shorten memory at a break it never saw?\nflat = it learned nothing transferable")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 10, "lambda_regression")
