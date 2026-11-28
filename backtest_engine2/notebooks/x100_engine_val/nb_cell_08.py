# =================================================================================================
# x100 CELL 8 — CALIBRATION AS A GATE, P&L AS THE WEIGHT.
#
# WHY. Our decision uses TWO numbers:   (expected move - cost) / uncertainty > threshold
#                                        \___ forecast ___/     \_ error bar _/
# Cell 7 measured that likelihood scoring hands 96% of its verdict to the ERROR BAR (confidence
# term) and ~4% to the FORECAST (accuracy term) — the two filters are a dead heat on direction.
# So the current mixture picks its forecaster on a skill we never consume, and lets that filter's
# wild mean (b = -137) through unchecked.
#
# But scoring on money alone leaves the error bar unguarded, and we DIVIDE by it. A junk denominator
# does not fail loudly; it just trades too often or too rarely and you find out on a holdout.
#
# SO: use each test for the half it actually grades.
#     GATE    likelihood/calibration  -> a filter may only participate if its stated uncertainty
#             matches the errors it makes.  |resid|/sqrt(S) running mean within [0.65, 0.95]
#             (0.798 = half-normal mean, the calibrated value). This guards the DENOMINATOR.
#     WEIGHT  realised P&L per bar among the survivors -> favours filters whose CALLS paid.
#             This guards the NUMERATOR.
#
# Both are computed from data already seen at that bar. No look-ahead: the gate and the weight at
# bar i use only observations whose forward window closed at or before i.
#
# HONEST LABEL: this is OUR design, not the book's. Ch3 gives sequential belief updating; nothing in
# Chen & Ankenman says how to arbitrate between models of different memory. The gate bounds [0.65,
# 0.95] and the P&L half-life are chosen by us — the same class of free parameter that produced the
# lambda failure. They are swept below rather than asserted, and none of it has touched a holdout.
#
# TRAIN ONLY. VAL is closed (SPLITS.md #1, #2). A real test would be TEST, pre-registered.
# =================================================================================================
CAL_LO, CAL_HI = 0.65, 0.95        # calibrated band around the half-normal mean 0.798
PNL_HL = [250, 1000, 4000]         # P&L weighting half-life in observations, swept


def gated_mixture(x, lg, lams, pnl_hl, cal_lo=CAL_LO, cal_hi=CAL_HI, hf=HF6, flip_at=None):
    """Calibration decides WHO may vote; recent P&L decides HOW MUCH each vote counts."""
    K, n = len(lams), len(x)
    m = [np.zeros(2) for _ in range(K)]
    P = [np.eye(2) * 1e6 for _ in range(K)]
    s2 = [np.nan] * K
    cal_n = np.zeros(K); cal_s = np.zeros(K)          # running mean of |resid|/sqrt(S)
    pnl = np.zeros(K)                                  # decayed realised P&L per filter
    decay = 0.5 ** (1.0 / pnl_hl)
    yh = np.full(n, np.nan); vv = np.full(n, np.nan)
    wpath = np.full((n, K), np.nan); bpath = np.full((n, K), np.nan)
    ngate = np.full(n, np.nan)
    nobs = 0
    xs = x.copy()
    if flip_at is not None:
        xs[flip_at:] = -xs[flip_at:]
    prev_call = [0.0] * K                              # each filter's last directional call
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(xs[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            z = np.array([1.0, xs[j]])
            for k in range(K):
                if np.isfinite(s2[k]):
                    S = float(z @ P[k] @ z) + s2[k]
                    e = r - float(z @ m[k])
                    cal_s[k] += abs(e) / np.sqrt(S); cal_n[k] += 1          # GATE input
                    pnl[k] = decay * pnl[k] + (1 - decay) * (prev_call[k] * r)  # WEIGHT input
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
        if nobs >= MIN_OBS and np.isfinite(xs[i]):
            zt = np.array([1.0, xs[i]])
            yk = np.array([float(zt @ m[k]) for k in range(K)])
            vk = np.array([max(float(zt @ P[k] @ zt), 1e-12) for k in range(K)])
            cal = np.where(cal_n > 0, cal_s / np.maximum(cal_n, 1), np.nan)
            ok = (cal >= cal_lo) & (cal <= cal_hi)                          # THE GATE
            if not ok.any():
                ok = np.ones(K, dtype=bool)                                 # nobody calibrated: all vote
            sc = np.where(ok, np.exp(pnl / max(np.abs(pnl[ok]).max(), 1e-9)), 0.0)  # THE WEIGHT
            w = sc / sc.sum() if sc.sum() > 0 else ok / ok.sum()
            yh[i] = float(w @ yk)
            vv[i] = float(w @ (vk + (yk - yh[i]) ** 2))
            wpath[i] = w
            ngate[i] = ok.sum()
            for k in range(K):
                prev_call[k] = np.sign(yk[k])
        bpath[i] = [m[k][1] for k in range(K)]
    return yh, vv, wpath, bpath, ngate


print("=" * 116)
print("GATE + WEIGHT — calibration decides who votes, recent P&L decides how loudly")
print("=" * 116)
print(f"  gate band |resid|/sqrt(S) in [{CAL_LO}, {CAL_HI}]   (0.798 = calibrated)")
print(f"  cell 7 calibration on TRAIN: " +
      "  ".join(f"lam{l}={np.nanmean(RZ[:, k]):.3f}" for k, l in enumerate(LAMS7)))
print(f"  -> under this band, {sum(1 for k in range(K7) if CAL_LO <= np.nanmean(RZ[:, k]) <= CAL_HI)}"
      f" of {K7} filters are eligible to vote")

print(f"\n{'P&L half-life':>15}{'mean filters voting':>22}{'mean |mixture b|':>19}"
      f"{'final forecast':>17}{'final sd':>11}")
STORE = {}
for hl in PNL_HL:
    yh, vv, wp, bp, ng = gated_mixture(_fz, _lg, LAMS7, hl)
    STORE[hl] = (yh, vv, wp, bp, ng)
    mb = np.nansum(wp * bp, axis=1)
    print(f"{hl:>15,}{np.nanmean(ng):>22.2f}{np.nanmean(np.abs(mb)):>19.2f}"
          f"{yh[-1]:>17.2f}{np.sqrt(vv[-1]):>11.2f}")

print("\n  for comparison, cell 6's ungated likelihood mixture: forecast +108.18 bp, sd 22.93,")
print("  driven by lam=0.99 at b = -137 — a filter that won on error bars, not on calls.")

# =================================================================================================
# DOES IT STILL NOTICE A REGIME FLIP?  the whole point of not fixing lambda
# =================================================================================================
print("\n" + "=" * 116)
print("SYNTHETIC SIGN FLIP — does gating cost us the adaptation we built this for?")
print("=" * 116)
flip8 = int(len(_fz) * 0.60)
print(f"{'P&L half-life':>15}{'bars to flip the mixture call':>32}{'days':>8}"
      f"{'mean filters voting after':>28}")
for hl in PNL_HL:
    yh, vv, wp, bp, ng = gated_mixture(_fz, _lg, LAMS7, hl, flip_at=flip8)
    mb = np.nansum(wp * bp, axis=1)
    pre = np.sign(np.nanmean(mb[max(0, flip8 - 500):flip8]))
    post = mb[flip8:]
    hit = np.where(np.isfinite(post) & (np.sign(post) != pre))[0]
    lag = hit[0] if len(hit) else np.nan
    print(f"{hl:>15,}" + (f"{lag:>32,.0f}{lag/24:>8.0f}" if np.isfinite(lag)
          else f"{'NEVER':>32}{'-':>8}") + f"{np.nanmean(ng[flip8:]):>28.2f}")
print(f"\n  cell 6 reference — single filters: lam=1.0 NEVER, lam=0.999 641 bars, "
      f"lam=0.995 422, lam=0.99 31")

print("\n" + "=" * 116)
print("--- what this is and is not ---")
print("  The gate guards the DENOMINATOR: only filters whose stated uncertainty matches their")
print("  errors may vote, so the 'am I sure enough' test keeps meaning something.")
print("  The weight guards the NUMERATOR: among those, the ones whose CALLS paid count more.")
print("  Neither half is now graded by a test it does not sit for.")
print("\n  OURS, NOT THE BOOK'S. Ch3 gives sequential updating; nothing in Chen & Ankenman")
print("  arbitrates between memories. The band and the half-life are free parameters of the same")
print("  kind that produced the lambda failure — swept above, not asserted, and untested on any")
print("  holdout. TRAIN only. VAL closed. A real test is TEST, pre-registered first.")
print("=" * 116)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
hl0 = PNL_HL[1]
yh0, vv0, wp0, bp0, ng0 = STORE[hl0]
for k, lam in enumerate(LAMS7):
    ax[0].plot(_ix, wp0[:, k], lw=1.4, color=PAL[k], label=f"lam={lam}")
ax[0].set_ylabel("weight")
ax[0].set_ylim(-0.02, 1.02)
ax[0].set_title(f"Who votes, and how loudly (P&L half-life {hl0:,})\ncalibration gates entry, "
                f"recent P&L sets the volume")
ax[0].legend(frameon=False, fontsize=8)

mb0 = np.nansum(wp0 * bp0, axis=1)
ax[1].plot(_ix, mb0, color=PAL[0], lw=1.5, label="gated + P&L-weighted b")
ax[1].plot(_ix, np.nansum(W * B, axis=1), color=GRAY, lw=1.2, ls="--",
           label="cell 6: likelihood-weighted b")
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].set_ylabel("mixture coefficient b")
ax[1].set_title("The mean we actually trade on\ngrey ran to -137 on a filter that won on error bars")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 8, "gated_pnl_mixture")
