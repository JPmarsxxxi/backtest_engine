# =================================================================================================
# x049 CELL 25 — WHY DID CPCV'S SHARPE REALLY COLLAPSE? Test the compounding-sequencing hypothesis.
#
# CPCV resets equity to initial_capital at the START of every segment (not just at split boundaries
# but at each of potentially several per split) -- meanwhile the single-path result compounds
# continuously across the WHOLE 3.2yr run. If most of the single-path Sharpe comes from trades being
# sized against equity that had ALREADY grown from earlier wins (compounding), CPCV's fresh-$1M-per-
# segment design would legitimately erase that advantage -- not a bug, a real (and informative)
# difference in what's being measured.
#
# TEST: recompute the single-path Sharpe using ARITHMETIC returns (pnl_t / initial_capital, never
# compounding) instead of the engine's compounding returns ((eq_t - eq_t-1)/eq_t-1). If this number
# is much closer to CPCV's, that confirms compounding-sequencing (not a bug) explains the gap.

import numpy as np

ANN_FACTOR_H = 24 * 365.25

def arithmetic_sharpe(result, initial_capital, ann_factor):
    pnl = result.pnl.to_numpy()  # dollar PnL per bar, NOT % return
    r_arith = pnl / initial_capital  # arithmetic return on the ORIGINAL capital, no compounding
    return r_arith.mean() / r_arith.std() * np.sqrt(ann_factor)

sharpe_compounding_basket = rep_basket.sharpe
sharpe_arith_basket = arithmetic_sharpe(result, 1_000_000.0, ANN_FACTOR_H)
sharpe_compounding_ada = rep_ada.sharpe
sharpe_arith_ada = arithmetic_sharpe(result_ada, 1_000_000.0, ANN_FACTOR_H)

print("Single-path Sharpe, COMPOUNDING (the number reported so far) vs ARITHMETIC (no compounding):")
print(f"  basket:   compounding={sharpe_compounding_basket:.3f}   arithmetic={sharpe_arith_basket:.3f}   "
      f"CPCV v2 mean={agg_basket_v2['sharpe_mean']:.3f}")
print(f"  ada-only: compounding={sharpe_compounding_ada:.3f}   arithmetic={sharpe_arith_ada:.3f}   "
      f"CPCV v2 mean={agg_ada_v2['sharpe_mean']:.3f}")

print("\nIf arithmetic ~= CPCV, the collapse is a real compounding-sequencing effect, not a bug:")
print(f"  basket:   |arith - cpcv| = {abs(sharpe_arith_basket - agg_basket_v2['sharpe_mean']):.3f}   "
      f"vs |compounding - cpcv| = {abs(sharpe_compounding_basket - agg_basket_v2['sharpe_mean']):.3f}")
print(f"  ada-only: |arith - cpcv| = {abs(sharpe_arith_ada - agg_ada_v2['sharpe_mean']):.3f}   "
      f"vs |compounding - cpcv| = {abs(sharpe_compounding_ada - agg_ada_v2['sharpe_mean']):.3f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(figsize=(9, 4.5))
labels = ["basket\ncompounding", "basket\narithmetic", "basket\nCPCV v2", "ADA\ncompounding", "ADA\narithmetic", "ADA\nCPCV v2"]
vals = [sharpe_compounding_basket, sharpe_arith_basket, agg_basket_v2['sharpe_mean'],
        sharpe_compounding_ada, sharpe_arith_ada, agg_ada_v2['sharpe_mean']]
colors = [PAL[0], PAL[3], PAL[7]] * 2
ax.bar(labels, vals, color=colors)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_ylabel("Sharpe")
ax.set_title("x049 — does removing compounding explain the CPCV Sharpe gap?")
fig.tight_layout()
cellplot(fig, 25, "compounding_check")
