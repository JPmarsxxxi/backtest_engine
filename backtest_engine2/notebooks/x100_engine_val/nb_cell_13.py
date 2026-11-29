# =================================================================================================
# x100 CELL 13 — JUST LOOK.  Correlate a wide set of candidate state variables against the target.
#
# Cells 10 and 12 fitted a regression on FIVE state variables I picked by intuition. R^2 0.0165 and
# 0.0099. I then spent three turns theorising about what the right variables SHOULD be. The user's
# correction: measure it. Throw a wide net of candidates at lam_star and see what actually moves
# with it, before proposing any more.
#
# TARGET: lam_star = which memory made the MOST MONEY over the next 200 bars (cell 11 established
# this is the right label; the forecast-error label picks the opposite filter and the two agree on
# only 34.3% of bars).
#
# CANDIDATES — the 5 originals plus everything else that is cheap and plausible, including:
#   * resid_autocorr rebuilt NON-OVERLAPPING (every HF-th bar). The original read 0.9055 against a
#     theoretical 0.917 from window overlap alone — it was measuring the ruler, not the model.
#   * a drift-to-noise proxy: how far b moved recently vs how far sd(b) says it should have. This is
#     the quantity state-space theory says the answer actually depends on; here it is just another
#     column to be measured like the rest, not asserted.
#
# NO FITTING. Spearman only, target and cross-correlations. If nothing clears |rho| ~ 0.1 there is
# nothing to regress on and the idea stops for want of an input, not for want of a method.
#
# TRAIN only, non-overlapping observations. VAL closed.
# =================================================================================================
from scipy.stats import spearmanr

YKb, EKb, ZSb, RRb = filter_bank(_fz, _lg, LAMS7)
n13, K13 = len(RRb), len(LAMS7)

# --- per-filter b path and its stated sd, needed for the drift proxy --------------------------------
BP = np.full((n13, K13), np.nan)
SDP = np.full((n13, K13), np.nan)
m_ = [np.zeros(2) for _ in range(K13)]
P_ = [np.eye(2) * 1e6 for _ in range(K13)]
s2_ = [np.nan] * K13
_nb = 0
for i in range(n13):
    j = i - HF6
    if j >= 0 and np.isfinite(_fz[j]) and np.isfinite(_lg[i]) and np.isfinite(_lg[j]):
        r = (_lg[i] - _lg[j]) * 1e4
        z = np.array([1.0, _fz[j]])
        for k in range(K13):
            if not np.isfinite(s2_[k]):
                s2_[k] = r ** 2 + 1.0
            Pm = P_[k] / LAMS7[k]
            S = float(z @ Pm @ z) + s2_[k]
            e = r - float(z @ m_[k])
            Kg = (Pm @ z) / S
            m_[k] = m_[k] + Kg * e
            P_[k] = (np.eye(2) - np.outer(Kg, z)) @ Pm
            s2_[k] = LAMS7[k] * s2_[k] + (1 - LAMS7[k]) * e ** 2 if LAMS7[k] < 1 else \
                (s2_[k] * _nb + e ** 2) / (_nb + 1)
        _nb += 1
    for k in range(K13):
        BP[i, k] = m_[k][1]
        SDP[i, k] = np.sqrt(max(P_[k][1, 1], 0))

S = lambda a: pd.Series(a)
ebar = np.nanmean(EKb, axis=1)
zbar = np.nanmean(ZSb, axis=1)
b0, sd0 = BP[:, 0], SDP[:, 0]                       # the lam=1.0 filter: our reference belief
lgs = S(_lg)

# non-overlapping residual autocorrelation — the mechanical overlap term is gone at stride HF
e_nol = pd.Series(np.where(np.arange(n13) % HF6 == 0, ebar, np.nan)).ffill()
ac_nol = e_nol.rolling(HF6 * 300, min_periods=HF6 * 100).apply(
    lambda v: np.corrcoef(v[::HF6][:-1], v[::HF6][1:])[0, 1]
    if np.isfinite(v[::HF6]).all() and len(v[::HF6]) > 3 else np.nan, raw=True).values

pnl0 = np.sign(np.r_[np.full(HF6, np.nan), YKb[:-HF6, 0]]) * RRb

CAND = {
    "disagreement":      np.nanstd(YKb, axis=1) / np.maximum(np.nanmean(np.abs(YKb), axis=1), 1e-6),
    "resid_ac_OVERLAP":  S(ebar).rolling(500, min_periods=200).apply(
                             lambda v: np.corrcoef(v[:-1], v[1:])[0, 1], raw=True).values,
    "resid_ac_NONOVER":  ac_nol,
    "calib_drift":       S(zbar).rolling(1000, min_periods=300).mean().values - 0.798,
    "abs_z_resid":       zbar,
    "rv_ratio":          (lgs.diff().rolling(24).std() / lgs.diff().rolling(24 * 30).std()).values,
    "DRIFT_over_NOISE":  np.abs(S(b0).diff(200).values) / np.maximum(sd0, 1e-9),
    "b_level":           b0,
    "b_sd":              sd0,
    "b_spread_filters":  np.nanstd(BP, axis=1),
    "roll_hit_1000":     S(pnl0 > 0).rolling(1000, min_periods=300).mean().values,
    "roll_pnl_1000":     S(pnl0).rolling(1000, min_periods=300).mean().values,
    "roll_bias_resid":   S(ebar).rolling(1000, min_periods=300).mean().values,
    "roll_sd_resid":     S(ebar).rolling(1000, min_periods=300).std().values,
    "feat_abs_z":        np.abs(_fz),
    "rv_24h":            lgs.diff().rolling(24).std().values * 1e4,
}

# --- target: P&L-optimal lambda, same as cell 12 ------------------------------------------------------
pnl_k = np.full((n13, K13), np.nan)
for k in range(K13):
    pnl_k[:, k] = np.sign(np.r_[np.full(HF6, np.nan), YKb[:-HF6, k]]) * RRb
lam_star13 = np.full(n13, np.nan)
for i in range(n13 - K_LAB):
    w = pnl_k[i:i + K_LAB]
    if np.isfinite(w).sum() > K_LAB * 0.5 * K13:
        lam_star13[i] = LAMS7[int(np.nanargmax(np.nanmean(w, axis=0)))]

names = list(CAND)
M13 = np.column_stack([CAND[k] for k in names])
sel = (np.arange(n13) % HF6 == 0)                        # NON-OVERLAPPING observations
ok13 = sel & np.isfinite(lam_star13) & np.isfinite(M13).all(axis=1)
X13, y13 = M13[ok13], lam_star13[ok13]

print("=" * 104)
print(f"CORRELATION WITH THE TARGET — n = {ok13.sum():,} non-overlapping bars")
print("=" * 104)
print(f"{'candidate':>22}{'spearman vs lam*':>20}{'|rho|':>9}{'t':>9}{'':>6}")
rows13 = []
for i, nm in enumerate(names):
    rho = spearmanr(X13[:, i], y13).statistic
    t = rho * np.sqrt(len(y13) - 2) / np.sqrt(max(1 - rho ** 2, 1e-12))
    rows13.append((nm, rho, t))
for nm, rho, t in sorted(rows13, key=lambda r: -abs(r[1])):
    flag = "<-- usable" if abs(rho) >= 0.10 else ""
    print(f"{nm:>22}{rho:>20.4f}{abs(rho):>9.4f}{t:>9.2f}{flag:>6}")

best13 = [r for r in rows13 if abs(r[1]) >= 0.10]
print(f"\n  candidates clearing |rho| >= 0.10 : {len(best13)} of {len(names)}"
      f"   {[r[0] for r in sorted(best13, key=lambda r: -abs(r[1]))]}")

print("\n" + "=" * 104)
print("CROSS-CORRELATION — are the usable ones saying the same thing?")
print("=" * 104)
top = [nm for nm, _, _ in sorted(rows13, key=lambda r: -abs(r[1]))[:8]]
ti = [names.index(nm) for nm in top]
print(f"{'':>22}" + "".join(f"{nm[:9]:>11}" for nm in top))
for a, ia in zip(top, ti):
    line = f"{a:>22}"
    for ib in ti:
        line += f"{spearmanr(X13[:, ia], X13[:, ib]).statistic:>11.2f}"
    print(line)

print("\n" + "=" * 104)
print("--- what this says ---")
if not best13:
    print("  NOTHING clears |rho| 0.10. Sixteen candidates, including the theory-derived")
    print("  drift-to-noise ratio and the repaired non-overlapping autocorrelation. There is no")
    print("  input to regress on — the idea stops for want of a usable state variable, not for")
    print("  want of a method or a label.")
else:
    print(f"  {len(best13)} candidate(s) carry something. Cross-correlations above say whether they")
    print("  are separate information or one variable wearing several names.")
oa = [r for r in rows13 if r[0] == "resid_ac_OVERLAP"][0]
na = [r for r in rows13 if r[0] == "resid_ac_NONOVER"][0]
print(f"\n  the sampling repair: overlapping {oa[1]:+.4f} -> non-overlapping {na[1]:+.4f}")
dn = [r for r in rows13 if r[0] == "DRIFT_over_NOISE"][0]
print(f"  the theory-derived candidate (drift/noise): {dn[1]:+.4f}  (t {dn[2]:+.2f})")
print("  TRAIN only, no fitting, no holdout touched.")
print("=" * 104)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
srt = sorted(rows13, key=lambda r: abs(r[1]))
ax[0].barh([r[0] for r in srt], [abs(r[1]) for r in srt],
           color=[PAL[0] if abs(r[1]) >= 0.10 else GRAY for r in srt])
ax[0].axvline(0.10, color=PAL[5], ls="--", lw=1.6, label="|rho| = 0.10")
ax[0].set_xlabel("|spearman| vs the P&L-optimal lambda")
ax[0].set_title("Does ANY observable state say which memory to use?\nbars left of the line carry nothing")
ax[0].tick_params(axis="y", labelsize=7.5)
ax[0].legend(frameon=False, fontsize=9)

C = np.array([[spearmanr(X13[:, ia], X13[:, ib]).statistic for ib in ti] for ia in ti])
im = ax[1].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_xticks(range(len(top))); ax[1].set_xticklabels([t[:10] for t in top], fontsize=7, rotation=35, ha="right")
ax[1].set_yticks(range(len(top))); ax[1].set_yticklabels([t[:12] for t in top], fontsize=7)
for a_ in range(len(top)):
    for b_ in range(len(top)):
        ax[1].text(b_, a_, f"{C[a_, b_]:.2f}", ha="center", va="center", fontsize=7)
ax[1].set_title("Top 8 candidates against each other\nred/blue blocks = one variable, several names")
fig.colorbar(im, ax=ax[1])

fig.tight_layout()
cellplot(fig, 13, "candidate_correlations")
