# =================================================================================================
# x049 CELL 27 — PROPER GENERATIVE MONTE CARLO, FULL SCALE: 50 paths x 3 generators x 2 strategies
# =================================================================================================
import numpy as np
import pandas as pd
import time
from joblib import Parallel, delayed

N_PATHS = 50

def run_mc_for_strategy(strategy_cls, cost_model, label, base_seed):
    out = {}
    for gi, (gen_name, gen) in enumerate(gens.items()):
        t0 = time.time()
        sharpes = Parallel(n_jobs=-1)(
            delayed(_run_one_mc_path)(gen, base_seed + gi * 100_000 + i, DATES, ASSETS, strategy_cls,
                                       cost_model, WARMUP_BARS, THRESH_H, ANN_FACTOR_H)
            for i in range(N_PATHS)
        )
        sharpes = np.array(sharpes)
        dt = time.time() - t0
        out[gen_name] = sharpes
        print(f"  {label}/{gen_name:16s} n={N_PATHS}  wall={dt:.0f}s  "
              f"mean={sharpes.mean():+.3f} sd={sharpes.std():.3f} "
              f"q05={np.quantile(sharpes,0.05):+.3f} q50={np.quantile(sharpes,0.50):+.3f} q95={np.quantile(sharpes,0.95):+.3f}")
    return out

print("=== ADA-ONLY full generative MC ===")
mc_ada_full = run_mc_for_strategy(AdaPropagationStrategy, costs_ada, "ada", base_seed=10_000)

print("\n=== BASKET full generative MC ===")
mc_basket_full = run_mc_for_strategy(BtcPropagationStrategy, costs, "basket", base_seed=20_000)

print(f"\nReal single-path Sharpe: basket={rep_basket.sharpe:.3f}  ada={rep_ada.sharpe:.3f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for i, (name, s) in enumerate(mc_ada_full.items()):
    axes[0].hist(s, bins=20, alpha=0.5, label=name, color=PAL[i])
axes[0].axvline(rep_ada.sharpe, color="black", lw=2, label=f"real ({rep_ada.sharpe:.2f})")
axes[0].legend(fontsize=8)
axes[0].set_title("ADA-only — generative MC Sharpe distributions (BTC co-generated)")
for i, (name, s) in enumerate(mc_basket_full.items()):
    axes[1].hist(s, bins=20, alpha=0.5, label=name, color=PAL[i])
axes[1].axvline(rep_basket.sharpe, color="black", lw=2, label=f"real ({rep_basket.sharpe:.2f})")
axes[1].legend(fontsize=8)
axes[1].set_title("Basket — generative MC Sharpe distributions (BTC co-generated)")
fig.tight_layout()
cellplot(fig, 27, "generative_mc_full")
