# =================================================================================================
# x100 CELL 15 — HOW HARD SHOULD THE DIAL SWING?  Amplify the fitted lambda and measure both sides.
#
# WHY THIS EXISTS. For two turns I asserted that widening lambda's range would be "noise-chasing".
# The user pushed back and the assertion does not survive the comparison:
#
#     the trading signal we were happy to trade   IC   0.09
#     the lambda predictor I called too weak      rho  0.27   (t -9.9, R^2 5%)
#
# The predictor steering the dial is THREE TIMES STRONGER than the signal the whole strategy was
# built on. Whether forcing it wider helps is an empirical question, and I was answering it by
# assertion. Least squares shrinks its own slope in proportion to R^2 — that is correct for
# MINIMISING SQUARED ERROR ON lam_star, but our objective is not that. It is money.
#
# THE TEST. Take cell 14's fitted lambda_t, de-mean it, multiply the deviation by a gain G, add it
# back. G=1 is the fitted regression. G>1 forces a wider swing. Then measure BOTH sides on data the
# fit never saw:
#
#   ADAPTATION   on a held-out synthetic sign flip: how fast does the belief's b cross zero, and
#                what is the P&L over the 2000 bars after the break?
#   STABILITY    on the UNFLIPPED real series: P&L and hit rate over the same span. If a gain only
#                buys break-speed by wrecking calm periods, that shows up here.
#
# There will be a G where it tips from adapting to flinching. That point is measurable rather than
# arguable, which is the whole point of the cell.
#
# HONEST NOTE ON WHAT THIS CAN CONCLUDE: G is being chosen by looking at outcomes on TRAIN and on
# synthetic flips. That is the same selection-on-a-stable-sample trap as the original lambda, one
# level up — so a good G here is a hypothesis, not a result. Recorded before the numbers.
#
# TRAIN + synthetic only. VAL closed (SPLITS.md #1, #2).
# =================================================================================================
GAINS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
FLIP15 = int(len(_fz) * 0.60)
POST = 2000


def run_adaptive(x, lg, gain, reg, lams=LAMS7, hf=HF6, lo=LAM_LO, hi=LAM_HI):
    """One belief whose lambda is set per bar by the fitted regression, amplified by `gain`.

    gain = 0 -> constant lambda at the fitted mean.  gain = 1 -> the regression as fitted.
    Returns b path, the lambda actually used, and per-bar directional P&L.
    """
    n = len(x)
    _, ek_all, _, rr = filter_bank(x, lg, lams, hf)          # bank only supplies the ac feature
    ac = ac_nonoverlap(np.nanmean(ek_all, axis=1), n, hf)
    lam_raw = reg[0] + reg[1] * ac
    base = np.nanmean(lam_raw)
    lam_t = np.clip(base + gain * (lam_raw - base), lo, hi)
    lam_t = np.where(np.isfinite(lam_t), lam_t, base)

    m = np.zeros(2); P = np.eye(2) * 1e6; s2 = np.nan; nobs = 0
    b = np.full(n, np.nan); yh = np.full(n, np.nan); pnl = np.full(n, np.nan)
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(x[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            z = np.array([1.0, x[j]])
            if not np.isfinite(s2):
                s2 = r ** 2 + 1.0
            if np.isfinite(yh[j]):
                pnl[i] = np.sign(yh[j]) * r                   # the call made hf bars ago
            lam = lam_t[i]
            Pm = P / lam
            S = float(z @ Pm @ z) + s2
            e = r - float(z @ m)
            Kg = (Pm @ z) / S
            m = m + Kg * e
            P = (np.eye(2) - np.outer(Kg, z)) @ Pm
            s2 = lam * s2 + (1 - lam) * e ** 2
            nobs += 1
        b[i] = m[1]
        if np.isfinite(x[i]):
            yh[i] = float(np.array([1.0, x[i]]) @ m)
    return b, lam_t, pnl


x_flip = _fz.copy()
x_flip[FLIP15:] = -x_flip[FLIP15:]

print("=" * 116)
print("AMPLIFYING THE DIAL — both sides measured, on data the fit never saw")
print("=" * 116)
print(f"  fitted regression (cell 14, augmented): lambda = {reg_aug1[0]:.5f} "
      f"{reg_aug1[1]:+.5f} * resid_ac")
print(f"  gain 1.0 = as fitted.  gain 0 = a constant lambda at the fitted mean.")
print(f"\n{'gain':>7}{'lam range used':>20}{'--- BREAK: b crosses 0':>26}{'P&L/bar':>10}"
      f"{'|':>3}{'--- CALM: P&L/bar':>20}{'hit %':>9}{'|':>3}{'reads':>8}")
rows15 = []
for G in GAINS:
    b_f, lam_f, pnl_f = run_adaptive(x_flip, _lg, G, reg_aug1)
    b_c, lam_c, pnl_c = run_adaptive(_fz, _lg, G, reg_aug1)

    pre_sign = np.sign(np.nanmean(b_f[max(0, FLIP15 - 500):FLIP15]))
    seg = b_f[FLIP15:]
    hit = np.where(np.isfinite(seg) & (np.sign(seg) != pre_sign))[0]
    lag = hit[0] if len(hit) else np.nan

    p_break = np.nanmean(pnl_f[FLIP15:FLIP15 + POST])
    p_calm = np.nanmean(pnl_c[FLIP15:FLIP15 + POST])
    h_calm = np.nanmean(pnl_c[FLIP15:FLIP15 + POST] > 0)
    used = f"{np.nanmin(lam_f):.4f}-{np.nanmax(lam_f):.4f}"
    read = ("evidence" if (np.isfinite(lag) and lag >= 129) else
            "FLINCH" if np.isfinite(lag) else "never")
    rows15.append({"G": G, "lag": lag, "p_break": p_break, "p_calm": p_calm,
                   "h_calm": h_calm, "used": used, "read": read})
    print(f"{G:>7.1f}{used:>20}"
          + (f"{lag:>20,.0f} bars" if np.isfinite(lag) else f"{'never':>26}")
          + f"{p_break:>10.2f}{'|':>3}{p_calm:>20.2f}{100*h_calm:>8.1f}%{'|':>3}{read:>8}")

R15 = pd.DataFrame(rows15)
print(f"\n  the ~129-observation evidence floor = {129} bars here (12h non-overlapping at hourly).")
print(f"  a lag BELOW that is not detection, it is reacting to noise.")

print("\n" + "=" * 116)
print("--- what the two sides say ---")
base_calm = float(R15[R15.G == 1.0].p_calm.iloc[0])
best_break = R15.loc[R15.p_break.idxmax()]
best_calm = R15.loc[R15.p_calm.idxmax()]
print(f"  best P&L AFTER A BREAK ...... gain {best_break.G:>5.1f}  ({best_break.p_break:+.2f} bp/bar,"
      f" lag {best_break.lag if np.isfinite(best_break.lag) else float('nan'):,.0f} bars)")
print(f"  best P&L IN CALM ............ gain {best_calm.G:>5.1f}  ({best_calm.p_calm:+.2f} bp/bar)")
same = best_break.G == best_calm.G
print(f"  same gain wins both? ........ {same}")
if not same:
    print("  -> there IS a trade-off: the gain that adapts fastest is not the gain that survives calm.")
    print("     Which end you want is a risk preference, not a measurement.")
else:
    print("  -> no trade-off found at these gains; one setting dominates on both sides.")
print("\n  CAVEAT, recorded before the numbers: G is being chosen by looking at TRAIN and synthetic")
print("  outcomes — the same selection-on-a-stable-sample trap as the original lambda, one level up.")
print("  A good G here is a hypothesis. VAL is closed; any real test is TEST, pre-registered.")
print("=" * 116)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
gg = R15.G.values
ax[0].plot(gg, R15.p_break, marker="o", ms=6, lw=2, color=PAL[0], label="P&L after a break")
ax[0].plot(gg, R15.p_calm, marker="s", ms=5, lw=2, color=GRAY, label="P&L in calm")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xscale("symlog")
ax[0].set_xlabel("gain applied to the fitted lambda")
ax[0].set_ylabel("bp per bar")
ax[0].set_title("Both sides of the dial\nwhere the two lines cross is the trade-off")
ax[0].legend(frameon=False, fontsize=9)

lags = [r.lag if np.isfinite(r.lag) else np.nan for _, r in R15.iterrows()]
ax[1].plot(gg, lags, marker="o", ms=6, lw=2, color=PAL[0])
ax[1].axhline(129, color=PAL[5], ls="--", lw=1.8, label="evidence floor ~129 obs")
ax[1].set_xscale("symlog")
ax[1].set_xlabel("gain")
ax[1].set_ylabel("bars until the belief flips sign")
ax[1].set_title("How fast it notices\nbelow the dashed line is flinching, not detecting")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 15, "lambda_gain_sweep")
