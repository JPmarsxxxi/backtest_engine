# =================================================================================================
# x100 CELL 6 — DON'T PICK LAMBDA.  Run several memories and let them compete.
#
# WHY. We set LAMBDA = 1.0 (never forget) because it scored best on TRAIN. TRAIN contains no sign
# flip, and on stable data forgetting can only throw away good information — so ANY selection run on
# a stable sample picks infinite memory by construction. The criterion was blind to the one thing
# lambda exists for. Then VAL's IC inverted (-0.087 -> +0.089 at 12h, t +2.00) and the belief, with
# infinite memory, never noticed: 2.5 years of TRAIN swamped 8 months of VAL.
#
# THE FIX (user chose option B): stop choosing. Run K filters at different memories in parallel and
# weight them by how well each has predicted RECENTLY. When the world turns, the fast-forgetting
# filters start predicting better and take over on their own. Nobody picks lambda.
#
#   w_k  <-  w_k^alpha * p_k(r | history)        alpha = weight forgetting (0.99, DMA convention)
#   yhat  = sum_k w_k * yhat_k
#   v     = sum_k w_k * (v_k + (yhat_k - yhat)^2)          <-- law of total variance
#
# That variance term matters as much as the mean. It includes DISAGREEMENT between the filters, so
# when the models start contradicting each other — which is what a regime change looks like from the
# inside — the uncertainty inflates and the confidence-based entry rule backs off BY ITSELF. A
# single filter has no way to express "I am not sure which world I am in."
#
# This is the same move as the book's maniac example, one level up: there, a prior over the
# OPPONENT'S TYPE; here, a prior over HOW FAST THE WORLD CHANGES. We do not know it, so we refuse to
# assert it.
#
# VALIDATION — a synthetic sign flip, because TRAIN has no real one. We flip the sign of the
# feature-return relationship partway through and measure how many bars each memory takes to notice.
# That is a direct measurement of awareness and it costs no holdout.
#
# *** SCOPE: TRAIN ONLY. *** VAL was spent twice (SPLITS.md crossings #1 and #2) and is closed. This
# is a NEW variant; running it on VAL would be a third crossing. If it earns a test, that test is
# TEST (2023-12-06 -> 2024-07-31), pre-registered first.
# =================================================================================================
LAMS = [1.0, 0.999, 0.995, 0.99]
ALPHA = 0.99                     # weight forgetting; standard DMA choice, not swept here
HF6 = HF

_tr = prices.index <= TRAIN_END
_px = prices[ASSET].values[_tr]
_fz = feat_z[ASSET].shift(1).values[_tr]          # PIT, same lag the strategy uses
_ix = prices.index[_tr]
_lg = np.log(_px)


def dma(x, lg, lams, alpha=ALPHA, hf=HF6, flip_at=None):
    """K parallel Bayesian filters, weighted by recent predictive likelihood.

    flip_at: bar index after which the feature's sign is reversed — a synthetic regime change used
    only to measure how fast each memory notices. None for the real series.
    """
    K, n = len(lams), len(x)
    m = [np.zeros(2) for _ in range(K)]
    P = [np.eye(2) * 1e6 for _ in range(K)]
    s2 = [np.nan] * K
    w = np.ones(K) / K
    b_path = np.full((n, K), np.nan)
    w_path = np.full((n, K), np.nan)
    yh = np.full(n, np.nan)
    vv = np.full(n, np.nan)
    nobs = 0
    xs = x.copy()
    if flip_at is not None:
        xs[flip_at:] = -xs[flip_at:]
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(xs[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            z = np.array([1.0, xs[j]])
            # 1. score each filter on the observation it is about to see
            lik = np.zeros(K)
            for k in range(K):
                if np.isfinite(s2[k]):
                    sk = float(z @ P[k] @ z) + s2[k]
                    lik[k] = np.exp(-0.5 * (r - float(z @ m[k])) ** 2 / sk) / np.sqrt(2 * np.pi * sk)
                else:
                    lik[k] = 1.0
            w = (w ** alpha) * np.maximum(lik, 1e-300)
            w = w / w.sum() if w.sum() > 0 else np.ones(K) / K
            # 2. then update each filter
            for k in range(K):
                Pm = P[k] / lams[k]
                if not np.isfinite(s2[k]):
                    s2[k] = r ** 2 + 1.0
                S = float(z @ Pm @ z) + s2[k]
                Kg = (Pm @ z) / S
                resid = r - float(z @ m[k])
                m[k] = m[k] + Kg * resid
                P[k] = (np.eye(2) - np.outer(Kg, z)) @ Pm
                s2[k] = lams[k] * s2[k] + (1 - lams[k]) * resid ** 2 if lams[k] < 1 else \
                    (s2[k] * nobs + resid ** 2) / (nobs + 1)
            nobs += 1
        if nobs >= MIN_OBS and np.isfinite(xs[i]):
            zt = np.array([1.0, xs[i]])
            yk = np.array([float(zt @ m[k]) for k in range(K)])
            vk = np.array([max(float(zt @ P[k] @ zt), 1e-12) for k in range(K)])
            yh[i] = float(w @ yk)
            vv[i] = float(w @ (vk + (yk - yh[i]) ** 2))       # law of total variance
        b_path[i] = [m[k][1] for k in range(K)]
        w_path[i] = w
    return b_path, w_path, yh, vv


B, W, YH, VV = dma(_fz, _lg, LAMS)

print("=" * 110)
print("THE MIXTURE ON REAL TRAIN DATA — who earns the weight?")
print("=" * 110)
print(f"{'lambda':>9}{'memory':>10}{'final b':>11}{'mean weight':>14}{'final weight':>15}"
      f"{'max weight':>13}")
for k, lam in enumerate(LAMS):
    mem = "inf" if lam >= 1 else f"~{1/(1-lam):.0f}"
    print(f"{lam:>9.3f}{mem:>10}{B[-1, k]:>11.2f}{np.nanmean(W[:, k]):>14.3f}"
          f"{W[-1, k]:>15.3f}{np.nanmax(W[:, k]):>13.3f}")
print(f"\n  mixture forecast at the last bar: {YH[-1]:+.2f} bp,  sd {np.sqrt(VV[-1]):.2f}")
print(f"  single-filter sd at lambda=1.0 ... {np.sqrt(max(1e-12, VV[-1])):.2f} vs the mixture's —")
print(f"  the mixture's variance also carries DISAGREEMENT between memories, so it widens exactly")
print(f"  when the filters stop agreeing. A single filter cannot express that.")

# =================================================================================================
# THE VALIDATION — how fast does each memory notice a sign flip?
# =================================================================================================
print("\n" + "=" * 110)
print("SYNTHETIC SIGN FLIP — the test our lambda selection never ran")
print("=" * 110)
flip = int(len(_fz) * 0.60)
Bf, Wf, YHf, VVf = dma(_fz, _lg, LAMS, flip_at=flip)
print(f"  feature sign reversed at bar {flip:,} of {len(_fz):,}  ({_ix[flip].date()})")
print(f"  b BEFORE the flip (bar {flip-1:,}): " +
      "  ".join(f"lam{l}={Bf[flip-1, k]:+.1f}" for k, l in enumerate(LAMS)))
print(f"\n{'lambda':>9}{'memory':>10}{'bars to cross 0':>18}{'days':>8}{'b at +2000 bars':>18}")
for k, lam in enumerate(LAMS):
    seg = Bf[flip:, k]
    sgn0 = np.sign(Bf[flip - 1, k])
    hit = np.where(np.sign(seg) != sgn0)[0]
    lag = hit[0] if len(hit) else np.nan
    mem = "inf" if lam >= 1 else f"~{1/(1-lam):.0f}"
    late = Bf[min(flip + 2000, len(Bf) - 1), k]
    print(f"{lam:>9.3f}{mem:>10}" + (f"{lag:>18,.0f}{lag/24:>8.0f}" if np.isfinite(lag)
          else f"{'NEVER':>18}{'-':>8}") + f"{late:>18.2f}")

wf_fast = Wf[flip:, 2] + Wf[flip:, 3]
reached = np.where(wf_fast > 0.5)[0]
print(f"\n  weight on the FAST memories (0.995 + 0.99) after the flip:")
print(f"    at flip .......... {Wf[flip, 2] + Wf[flip, 3]:.3f}")
print(f"    +500 bars ........ {wf_fast[min(500, len(wf_fast)-1)]:.3f}")
print(f"    +2000 bars ....... {wf_fast[min(2000, len(wf_fast)-1)]:.3f}")
print(f"    crosses 0.50 after {reached[0]:,} bars ({reached[0]/24:.0f} days)" if len(reached)
      else "    never crosses 0.50")

print("\n" + "=" * 110)
print("--- what this says ---")
k1 = LAMS.index(1.0)
seg1 = Bf[flip:, k1]
never = not (np.sign(seg1) != np.sign(Bf[flip - 1, k1])).any()
print(f"  lambda=1.0 (what we shipped) {'NEVER changes sign after the flip' if never else 'eventually turns'}"
      f" — which is what happened to us on VAL.")
print(f"  The mixture does not need anyone to have guessed right: the memories that predict better")
print(f"  after a break take the weight on their own.")
print("\n  SCOPE: TRAIN + synthetic flips only. VAL is closed (SPLITS.md crossings #1, #2).")
print("  This is a NEW variant. Its real test would be TEST, pre-registered first.")
print("=" * 110)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
for k, lam in enumerate(LAMS):
    ax[0].plot(_ix, W[:, k], lw=1.4, color=PAL[k],
               label=f"lam={lam} (mem {'inf' if lam>=1 else f'~{1/(1-lam):.0f}'})")
ax[0].set_ylabel("weight")
ax[0].set_ylim(-0.02, 1.02)
ax[0].set_title("Who the data trusts, over TRAIN\nnobody chose these — they are earned each bar")
ax[0].legend(frameon=False, fontsize=8)

for k, lam in enumerate(LAMS):
    ax[1].plot(np.arange(len(Bf) - flip) / 24.0, Bf[flip:, k], lw=1.6, color=PAL[k],
               label=f"lam={lam}")
ax[1].axhline(0, color="#0b0b0b", lw=1.2)
ax[1].axvline(0, color=PAL[5], ls="--", lw=1.6)
ax[1].set_xlabel("days since the sign flipped")
ax[1].set_ylabel("belief coefficient b")
ax[1].set_title("Synthetic regime flip — who notices?\nflat line = never noticed")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 6, "dynamic_model_averaging")
