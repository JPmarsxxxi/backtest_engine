# =================================================================================================
# x049 CELL 22 — STAGE 8 PIVOT: block-bootstrap + permutation null on REALIZED RETURNS
#
# WHY THE PIVOT: MonteCarloEngine synthesizes price panels via panel_from_returns(), which only
# builds `prices` -- it has no hook to also synthesize the external dist/thresh_lo features our
# strategy structurally depends on (BTC's signal, not one of the traded assets). Confirmed by a
# direct ValueError from Engine.__init__ inside the joblib worker. Extending the engine to
# co-generate a consistent driving-asset path is a real feature, out of scope tonight.
#
# FALLBACK (precedented -- #045 used exactly this shape, cell_09/09b): block bootstrap (resample
# blocks of the REAL return series -> null Sharpe distribution) + permutation (shuffle bar order,
# destroys any real timing structure -> the lookahead-leak-style null) directly on result.returns /
# result_ada.returns. Tests "does the specific timing of these trades beat random luck", not "does
# the full signal-detection pipeline survive a synthetic market" -- a narrower but still real and
# precedented question given the engine's actual capability.

import numpy as np
import pandas as pd

def block_bootstrap_sharpe(returns, ann_factor, n_reps=1000, block_len=48, seed=0):
    r = returns.dropna().to_numpy()
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    out = np.empty(n_reps)
    for i in range(n_reps):
        starts = rng.integers(0, n - block_len, size=n_blocks)
        sample = np.concatenate([r[s:s + block_len] for s in starts])[:n]
        mu, sd = sample.mean(), sample.std()
        out[i] = mu / sd * np.sqrt(ann_factor) if sd > 0 else 0.0
    return out

def permutation_sharpe(returns, ann_factor, n_reps=1000, seed=1):
    r = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(n_reps)
    for i in range(n_reps):
        sample = rng.permutation(r)
        mu, sd = sample.mean(), sample.std()
        out[i] = mu / sd * np.sqrt(ann_factor) if sd > 0 else 0.0
    return out

ANN_FACTOR_H = 24 * 365.25
N_REPS = 1000

real_sharpe_basket = rep_basket.sharpe
real_sharpe_ada = rep_ada.sharpe

bb_basket = block_bootstrap_sharpe(result.returns, ANN_FACTOR_H, N_REPS, block_len=48, seed=10)
perm_basket = permutation_sharpe(result.returns, ANN_FACTOR_H, N_REPS, seed=11)
bb_ada = block_bootstrap_sharpe(result_ada.returns, ANN_FACTOR_H, N_REPS, block_len=48, seed=20)
perm_ada = permutation_sharpe(result_ada.returns, ANN_FACTOR_H, N_REPS, seed=21)

def p_value(real, null):
    return (null >= real).mean()

print("STAGE 8 (fallback method) -- real Sharpe vs null distributions, n_reps=1000 each\n")
print(f"BASKET   real Sharpe = {real_sharpe_basket:.3f}")
print(f"  block-bootstrap null: mean={bb_basket.mean():+.3f} sd={bb_basket.std():.3f}  "
      f"p(null>=real) = {p_value(real_sharpe_basket, bb_basket):.3f}")
print(f"  permutation null:     mean={perm_basket.mean():+.3f} sd={perm_basket.std():.3f}  "
      f"p(null>=real) = {p_value(real_sharpe_basket, perm_basket):.3f}")

print(f"\nADA-ONLY real Sharpe = {real_sharpe_ada:.3f}")
print(f"  block-bootstrap null: mean={bb_ada.mean():+.3f} sd={bb_ada.std():.3f}  "
      f"p(null>=real) = {p_value(real_sharpe_ada, bb_ada):.3f}")
print(f"  permutation null:     mean={perm_ada.mean():+.3f} sd={perm_ada.std():.3f}  "
      f"p(null>=real) = {p_value(real_sharpe_ada, perm_ada):.3f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].hist(bb_basket, bins=40, alpha=0.6, label="block bootstrap", color=PAL[0])
axes[0].hist(perm_basket, bins=40, alpha=0.6, label="permutation", color=PAL[3])
axes[0].axvline(real_sharpe_basket, color="black", lw=2, label=f"real ({real_sharpe_basket:.2f})")
axes[0].legend(fontsize=8)
axes[0].set_title("Basket — Sharpe null distributions vs real")
axes[1].hist(bb_ada, bins=40, alpha=0.6, label="block bootstrap", color=PAL[1])
axes[1].hist(perm_ada, bins=40, alpha=0.6, label="permutation", color=PAL[3])
axes[1].axvline(real_sharpe_ada, color="black", lw=2, label=f"real ({real_sharpe_ada:.2f})")
axes[1].legend(fontsize=8)
axes[1].set_title("ADA-only — Sharpe null distributions vs real")
fig.tight_layout()
cellplot(fig, 22, "stage8_fallback_mc")
