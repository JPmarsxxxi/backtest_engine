# =================================================================================================
# x100 CELL 7 — WHY DOES THE FAST FILTER WIN THE WEIGHT?  Measure it, do not assume.
#
# Cell 6 handed lambda=0.99 (~100-observation memory) 80% of the weight, and it produced b = -137
# against a stable estimate of ~19, with a +108 bp forecast at sd 22.93 — 4.7 sigma of confidence.
#
# I claimed that was a known DMA pathology: a short memory forgets s2 too, reports a small residual
# variance, and a small variance makes the predictive density PEAKED, so the most overconfident
# model wins regardless of accuracy.
#
# THAT WAS AN INFERENCE, NOT A MEASUREMENT — and re-reading cell 6, it is probably wrong: the score
# is taken BEFORE the update, so it is a genuine one-step-ahead prediction, and a small s2 also
# makes the exponential penalty brutal when the filter is wrong. Overconfidence is punished there.
#
# So: decompose the log-likelihood into its two terms and look.
#
#     log lik = -resid^2 / (2S)   -   0.5*log(2*pi*S)
#               \__ ACCURACY __/      \_ CONFIDENCE _/
#
#   ACCURACY dominates    -> the mixture is working. b = -137 is a real, if wild, reading and the
#                            fast filter earns its weight by predicting better.
#   CONFIDENCE dominates  -> the weighting rewards small variance rather than good forecasts, and
#                            needs rethinking (without inventing a window to do it).
#
# ALSO CHECKED, because they are the two facts that actually look wrong:
#   is P too small for the fast filter?  compare sd(b) to the spread of b itself
#   is the forecast calibrated?          |resid| / sqrt(S) should average ~0.8 (half-normal mean)
#
# TRAIN only. No holdout touched. No fix proposed until the cause is measured.
# =================================================================================================
LAMS7 = LAMS
K7 = len(LAMS7)


def dma_diag(x, lg, lams, alpha=ALPHA, hf=HF6):
    """Cell 6's filter, instrumented: keeps the two log-likelihood terms per filter per bar."""
    K, n = len(lams), len(x)
    m = [np.zeros(2) for _ in range(K)]
    P = [np.eye(2) * 1e6 for _ in range(K)]
    s2 = [np.nan] * K
    w = np.ones(K) / K
    acc = np.full((n, K), np.nan)      # -resid^2 / (2S)
    con = np.full((n, K), np.nan)      # -0.5*log(2 pi S)
    Sv = np.full((n, K), np.nan)       # predictive variance
    rz = np.full((n, K), np.nan)       # standardised residual |r - yhat| / sqrt(S)
    bb = np.full((n, K), np.nan)
    sdb = np.full((n, K), np.nan)      # sd(b) from P
    s2v = np.full((n, K), np.nan)
    wv = np.full((n, K), np.nan)
    nobs = 0
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(x[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            z = np.array([1.0, x[j]])
            lik = np.zeros(K)
            for k in range(K):
                if np.isfinite(s2[k]):
                    S = float(z @ P[k] @ z) + s2[k]
                    e = r - float(z @ m[k])
                    acc[i, k] = -e ** 2 / (2 * S)
                    con[i, k] = -0.5 * np.log(2 * np.pi * S)
                    Sv[i, k] = S
                    rz[i, k] = abs(e) / np.sqrt(S)
                    lik[k] = np.exp(acc[i, k] + con[i, k])
                else:
                    lik[k] = 1.0
            w = (w ** alpha) * np.maximum(lik, 1e-300)
            w = w / w.sum() if w.sum() > 0 else np.ones(K) / K
            for k in range(K):
                Pm = P[k] / lams[k]
                if not np.isfinite(s2[k]):
                    s2[k] = r ** 2 + 1.0
                S2 = float(z @ Pm @ z) + s2[k]
                Kg = (Pm @ z) / S2
                e2 = r - float(z @ m[k])
                m[k] = m[k] + Kg * e2
                P[k] = (np.eye(2) - np.outer(Kg, z)) @ Pm
                s2[k] = lams[k] * s2[k] + (1 - lams[k]) * e2 ** 2 if lams[k] < 1 else \
                    (s2[k] * nobs + e2 ** 2) / (nobs + 1)
            nobs += 1
        for k in range(K):
            bb[i, k] = m[k][1]
            sdb[i, k] = np.sqrt(max(P[k][1, 1], 0))
            s2v[i, k] = s2[k] if np.isfinite(s2[k]) else np.nan
            wv[i, k] = w[k]
    return acc, con, Sv, rz, bb, sdb, s2v, wv


ACC, CON, SV, RZ, BB, SDB, S2V, WV = dma_diag(_fz, _lg, LAMS7)

print("=" * 118)
print("DECOMPOSING THE LIKELIHOOD — what is actually earning the weight?")
print("=" * 118)
print(f"{'lambda':>9}{'mean ACCURACY':>16}{'mean CONFIDENCE':>18}{'sum':>11}"
      f"{'vs lam=1.0':>13}{'mean weight':>13}")
base = None
for k, lam in enumerate(LAMS7):
    a_, c_ = np.nanmean(ACC[:, k]), np.nanmean(CON[:, k])
    tot = a_ + c_
    if k == 0:
        base = tot
    print(f"{lam:>9.3f}{a_:>16.4f}{c_:>18.4f}{tot:>11.4f}{tot-base:>+13.4f}"
          f"{np.nanmean(WV[:, k]):>13.3f}")

d_acc = np.nanmean(ACC[:, 3]) - np.nanmean(ACC[:, 0])
d_con = np.nanmean(CON[:, 3]) - np.nanmean(CON[:, 0])
print(f"\n  lam=0.99 beats lam=1.0 by {d_acc + d_con:+.4f} nats per observation, split as:")
print(f"    ACCURACY term   {d_acc:+.4f}   ({100*abs(d_acc)/(abs(d_acc)+abs(d_con)):.0f}% of the gap)")
print(f"    CONFIDENCE term {d_con:+.4f}   ({100*abs(d_con)/(abs(d_acc)+abs(d_con)):.0f}% of the gap)")
driver = "ACCURACY — the fast filter genuinely predicts better" if abs(d_acc) > abs(d_con) else \
         "CONFIDENCE — the weighting rewards small variance, not good forecasts"
print(f"    -> DRIVER: {driver}")

print("\n" + "=" * 118)
print("IS THE FAST FILTER OVERCONFIDENT?  a calibrated forecast has |resid|/sqrt(S) ~ 0.798")
print("=" * 118)
print(f"{'lambda':>9}{'mean |z|':>11}{'reading':>34}{'mean s2':>12}{'mean sd(b)':>13}"
      f"{'final b':>10}{'b / sd(b)':>12}")
for k, lam in enumerate(LAMS7):
    z_ = np.nanmean(RZ[:, k])
    rd = ("calibrated" if 0.70 < z_ < 0.92 else
          "OVERCONFIDENT — too sure" if z_ >= 0.92 else "under-confident — too vague")
    print(f"{lam:>9.3f}{z_:>11.3f}{rd:>34}{np.nanmean(S2V[:, k]):>12.0f}"
          f"{np.nanmean(SDB[:, k]):>13.2f}{BB[-1, k]:>10.1f}"
          f"{abs(BB[-1, k])/max(np.nanmean(SDB[:, k]), 1e-9):>12.1f}")

print("\n  |z| ~ 0.798 is the mean of a half-normal — what a correctly calibrated forecast gives.")
print("  Above that: the filter's stated uncertainty is too small for the errors it actually makes.")

print("\n" + "=" * 118)
print("--- verdict ---")
print(f"  the weight is driven by: {driver}")
mis = [LAMS7[k] for k in range(K7) if np.nanmean(RZ[:, k]) >= 0.92]
print(f"  filters that are overconfident: {mis if mis else 'none'}")
if abs(d_acc) > abs(d_con) and not mis:
    print("  -> NO BUG. The mixture works as intended; b = -137 is a real short-memory reading and")
    print("     the extreme forecast is what a 100-observation estimate legitimately looks like.")
elif mis:
    print("  -> The fast filters understate their own error. Their weight is partly bought with")
    print("     false certainty, and the mixture variance is too tight to back the trade off.")
print("  No fix proposed here. Cause first.")
print("=" * 118)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
xx = np.arange(K7)
ax[0].bar(xx - 0.2, [np.nanmean(ACC[:, k]) for k in range(K7)], width=0.4,
          color=PAL[0], label="ACCURACY  -e^2/2S")
ax[0].bar(xx + 0.2, [np.nanmean(CON[:, k]) for k in range(K7)], width=0.4,
          color=GRAY, label="CONFIDENCE  -0.5 log(2 pi S)")
ax[0].set_xticks(xx)
ax[0].set_xticklabels([f"{l}" for l in LAMS7])
ax[0].set_xlabel("lambda")
ax[0].set_ylabel("mean log-likelihood contribution, nats")
ax[0].set_title("Which term buys the weight?\nthe taller gap between filters is the driver")
ax[0].legend(frameon=False, fontsize=8)

ax[1].bar(xx, [np.nanmean(RZ[:, k]) for k in range(K7)],
          color=[PAL[0] if 0.70 < np.nanmean(RZ[:, k]) < 0.92 else PAL[5] for k in range(K7)])
ax[1].axhline(0.798, color="#0b0b0b", ls="--", lw=1.6, label="calibrated (half-normal mean)")
ax[1].set_xticks(xx)
ax[1].set_xticklabels([f"{l}" for l in LAMS7])
ax[1].set_xlabel("lambda")
ax[1].set_ylabel("mean |residual| / stated sd")
ax[1].set_title("Do the filters know how wrong they are?\nabove the line = claiming more certainty than earned")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 7, "likelihood_decomposition")
