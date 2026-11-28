"""
cell_C5.2 — C5 impostor check: is sum_taker_long_short_vol_ratio's apparent predictive power
secretly a same-bar look-ahead artifact (ratio and price move share the same 5-min interval)?

Rule pre-registered in cell_C5.2_rule.md BEFORE this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "notebooks/ea01_crypto"
CELL = "C5.2"

EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore: 2020-09-01 -> 2022-12-31 (SUBCLAIMS.md)
NOISE_FLOOR = 0.01
RATIO_THRESH = 3.0
MIN_N = 500

# ---------------------------------------------------------------------------
# Load — everything through the guard
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_taker_long_short_vol_ratio", "o", "c"], with_funding=False)
df = df[df.index < EXPLORE_END]  # explore slice only

ratio = df["sum_taker_long_short_vol_ratio"]

# same-bar return: fully inside the same 5-min interval as the ratio (the artifact under test)
same_bar_ret = np.log(df["bar_close"].astype(float) / df["o"].astype(float))

# next-bar return: the guard's minimum legitimate lag (entry_lag=1, horizon=1 bar = 5 min)
next_bar_ret = G.forward_return(df, "bar_close", "bar_close", 1, RUN, CELL, entry_lag=1)

# context-only: further horizons, not part of the headline comparison
ctx_horizons = {"15min_3bar": 3, "30min_6bar": 6, "60min_12bar": 12}
ctx_rets = {name: G.forward_return(df, "bar_close", "bar_close", h, RUN, CELL, entry_lag=1)
            for name, h in ctx_horizons.items()}


def spearman_block(x: pd.Series, y: pd.Series, label: str) -> dict:
    xy = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    n = len(xy)
    if n < 2:
        return {"label": label, "n": n, "rho": np.nan, "t": np.nan, "p": np.nan}
    rho, p = stats.spearmanr(xy["x"], xy["y"])
    t = rho * np.sqrt((n - 2) / (1 - rho**2)) if abs(rho) < 1 else np.inf
    return {"label": label, "n": n, "rho": rho, "t": t, "p": p}


rows = []
rows.append(spearman_block(ratio, same_bar_ret, "same_bar (lag0)"))
rows.append(spearman_block(ratio, next_bar_ret, "next_bar (5min, entry_lag=1, horizon=1)"))
for name, r in ctx_rets.items():
    rows.append(spearman_block(ratio, r, f"context_{name}"))

results = pd.DataFrame(rows)
print(results.to_string(index=False))

same = results.iloc[0]
nxt = results.iloc[1]

n_ok = (same["n"] >= MIN_N) and (nxt["n"] >= MIN_N)

abs_same, abs_next = abs(same["rho"]), abs(nxt["rho"])
both_below_floor = (abs_same < NOISE_FLOOR) and (abs_next < NOISE_FLOOR)
if abs_next > 0:
    ratio_val = abs_same / abs_next
else:
    ratio_val = np.inf
ratio_blowup = (not both_below_floor) and (abs_same >= NOISE_FLOOR) and (ratio_val > RATIO_THRESH)

# Confirm, as a hard fact about this pipeline, that the headline test (C5.3) cannot be built unlagged:
# G.forward_return raises GuardError for entry_lag < 1 -- verify this directly, not just assert it.
guard_blocks_unlagged = False
try:
    G.forward_return(df, "bar_close", "bar_close", 1, RUN, CELL, entry_lag=0)
except G.GuardError as e:
    guard_blocks_unlagged = True
    guard_error_msg = str(e)

if not n_ok:
    verdict = "inconclusive"
    reason = f"n below {MIN_N} floor: same_bar n={same['n']}, next_bar n={nxt['n']}"
elif ratio_blowup and not guard_blocks_unlagged:
    verdict = "refuted"
    reason = (f"|same-bar rho|={abs_same:.4f} > {RATIO_THRESH}x |next-bar rho|={abs_next:.4f} "
              f"(ratio={ratio_val:.2f}x) AND headline test is not strictly lagged")
else:
    verdict = "supported"
    if both_below_floor:
        reason = (f"both correlations below the {NOISE_FLOOR} noise floor "
                  f"(same={same['rho']:.4f}, next={nxt['rho']:.4f}) -- no artifact large enough to matter")
    elif not ratio_blowup:
        reason = (f"ratio={ratio_val:.2f}x <= {RATIO_THRESH}x threshold "
                  f"(same={same['rho']:.4f}, next={nxt['rho']:.4f})")
    else:
        reason = (f"ratio blew up ({ratio_val:.2f}x, same={same['rho']:.4f}, next={nxt['rho']:.4f}) "
                  f"but guard structurally blocks an unlagged headline test "
                  f"(GuardError confirmed on entry_lag=0: {guard_error_msg!r}) -- "
                  f"conjunction in the falsification rule cannot be satisfied in this pipeline")

print(f"\nratio |same|/|next| = {ratio_val:.3f}x  (threshold {RATIO_THRESH}x)")
print(f"guard blocks unlagged headline test: {guard_blocks_unlagged}")
print(f"\nVERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
labels = results["label"]
rhos = results["rho"]
colors = ["#d62728" if "same_bar" in l else "#1f77b4" for l in labels]
ax.bar(range(len(labels)), rhos, color=colors)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=30, ha="right")
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(NOISE_FLOOR, color="gray", linestyle="--", linewidth=0.8)
ax.axhline(-NOISE_FLOOR, color="gray", linestyle="--", linewidth=0.8)
ax.set_ylabel("Spearman rho (ratio vs bar return)")
ax.set_title(
    f"C5.2 supported: same-bar rho {same['rho']:.3f} vs next-bar rho {nxt['rho']:.3f}, "
    f"ratio {ratio_val:.1f}x <= {RATIO_THRESH}x"
    if verdict == "supported" and not ratio_blowup else
    f"C5.2 {verdict}: same-bar rho {same['rho']:.3f} vs next-bar rho {nxt['rho']:.3f} "
    f"(ratio {ratio_val:.1f}x)"
)
fig.tight_layout()
plot_path = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C5.2_same_vs_next_bar.png"
fig.savefig(plot_path, dpi=150)
print(f"\nplot saved: {plot_path}")
