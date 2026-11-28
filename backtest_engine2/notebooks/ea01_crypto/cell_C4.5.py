"""cell_C4.5 -- EDA: C4 "shape". Does the OI/price effect require large 24h OI RoC (tail) or hold
across the full RoC distribution?

Sub-claim (SUBCLAIMS.md, row C4.5): "Does the effect require large RoC (tail) or hold across the
full RoC distribution?" Falsified if quintile-monotonicity check: Spearman rank correlation between
RoC quintile and effect size <0.6 (i.e. not monotonic, suggesting a tail-only or noisy effect).

See cell_C4.5_rule.md for the full pre-registered decision rule and construction (written before
this file). Summary of construction: hold price-direction fixed (matched-window trailing 24h price
return sign), quintile-sort signed 24h OI RoC WITHIN that bucket, effect size = mean fwd-12h return
per quintile. Headline = Spearman rho on the price-up bucket's 5 quintile means. Price-down bucket
reported as context only, not decisive (asymmetric mechanism, stated in the rule file before running).
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C4.5"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 inclusive

ROC_LOOKBACK_BARS = 288   # 24h at 5-min bars, C4's pre-registered PIT lookback
HORIZON_BARS = 144        # 12h forward return, matches C4.3's own horizon
MIN_CELL_N = 500
RHO_THRESHOLD = 0.6

# ---------------------------------------------------------------------------
# 1. Load. Every load through the guard.
# ---------------------------------------------------------------------------
panel = G.panel("btcusdt", RUN, CELL, cols=["sum_open_interest", "o", "h", "l", "c"],
                 with_funding=False)
explore = panel[(panel.index >= EXPLORE_START) & (panel.index < EXPLORE_END)].copy()
print("explore rows:", len(explore), " span:", explore.index.min(), "->", explore.index.max())
print("sum_open_interest coverage in explore: %.3f%%" %
      (explore["sum_open_interest"].notna().mean() * 100))

# ---------------------------------------------------------------------------
# 2. Known defect (DATA_CARD.md / cell_C4.1_report.md): sum_open_interest reads exactly 0.0 on 127
# confirmed-glitch BTC bars (3 dated episodes). Null those bars before computing any RoC so a zero
# never enters a ratio -- matches cell_C4.4's handling.
# ---------------------------------------------------------------------------
oi = explore["sum_open_interest"].astype(float)
zero_mask = np.isclose(oi, 0.0, atol=1e-12)
n_zero = int(zero_mask.sum())
print(f"sum_open_interest exact-zero bars nulled: {n_zero}")
oi_clean = oi.mask(zero_mask)

# ---------------------------------------------------------------------------
# 3. Causal 24h OI RoC (signed) and matched-window (24h) trailing price return sign.
# ---------------------------------------------------------------------------
roc = oi_clean / oi_clean.shift(ROC_LOOKBACK_BARS) - 1.0
roc = roc.replace([np.inf, -np.inf], np.nan)

price_c = explore["bar_close"].astype(float)
price_ret_24h = price_c / price_c.shift(ROC_LOOKBACK_BARS) - 1.0
price_dir = np.sign(price_ret_24h)

explore = explore.assign(oi_roc_24h=roc, price_ret_24h=price_ret_24h, price_dir=price_dir)

# ---------------------------------------------------------------------------
# 4. Forward 12h return, entry_lag=1 (guard-enforced).
# ---------------------------------------------------------------------------
fwd = G.forward_return(explore, "bar_close", "bar_close", HORIZON_BARS, RUN, CELL, entry_lag=1)
explore = explore.assign(fwd_12h=fwd)

n_zero_price_dir = int((explore["price_dir"] == 0).sum())
print(f"bars with exactly-zero 24h price return (dropped): {n_zero_price_dir}")

work = explore[["oi_roc_24h", "price_dir", "fwd_12h"]].dropna().copy()
work = work[work["price_dir"] != 0]
print(f"usable rows (oi_roc_24h, price_dir!=0, fwd_12h all finite): {len(work):,}")

# ---------------------------------------------------------------------------
# 5. Within each price-direction bucket, quintile-sort signed OI RoC (static, full-explore cut,
# per cell_C4.5_rule.md construction step 4), compute mean fwd_12h per quintile.
# ---------------------------------------------------------------------------
def quintile_table(sub: pd.DataFrame) -> pd.DataFrame:
    sub = sub.copy()
    sub["quintile"] = pd.qcut(sub["oi_roc_24h"], 5, labels=[1, 2, 3, 4, 5])
    g = sub.groupby("quintile", observed=True)["fwd_12h"]
    tbl = g.agg(n="count", mean_fwd_12h="mean", std="std").reset_index()
    tbl["mean_fwd_12h_bp"] = tbl["mean_fwd_12h"] * 1e4
    tbl["se_bp"] = (tbl["std"] / np.sqrt(tbl["n"])) * 1e4
    tbl["t_stat"] = tbl["mean_fwd_12h_bp"] / tbl["se_bp"]
    return tbl[["quintile", "n", "mean_fwd_12h_bp", "se_bp", "t_stat"]]

up = work[work["price_dir"] > 0]
down = work[work["price_dir"] < 0]

up_tbl = quintile_table(up)
down_tbl = quintile_table(down)

print("\n" + "=" * 78)
print("PRICE-UP bucket (headline) -- OI-RoC quintile vs mean fwd-12h return")
print("=" * 78)
print(up_tbl.to_string(index=False))

print("\n" + "=" * 78)
print("PRICE-DOWN bucket (context only, not decisive) -- OI-RoC quintile vs mean fwd-12h return")
print("=" * 78)
print(down_tbl.to_string(index=False))

# ---------------------------------------------------------------------------
# 6. Headline Spearman: quintile index (1..5) vs quintile mean fwd_12h, price-up bucket.
# ---------------------------------------------------------------------------
up_quintile_idx = up_tbl["quintile"].astype(int).values
up_min_n = int(up_tbl["n"].min())
rho_up, p_up = spearmanr(up_quintile_idx, up_tbl["mean_fwd_12h_bp"].values)

down_quintile_idx = down_tbl["quintile"].astype(int).values
down_min_n = int(down_tbl["n"].min())
rho_down, p_down = spearmanr(down_quintile_idx, down_tbl["mean_fwd_12h_bp"].values)

print()
print(f"price-up bucket: min cell n = {up_min_n:,}  (floor: {MIN_CELL_N})")
print(f"HEADLINE Spearman rho (price-up quintile index vs mean fwd_12h) = {rho_up:.4f}  (p={p_up:.4f})")
print()
print(f"price-down bucket: min cell n = {down_min_n:,}  (context only)")
print(f"CONTEXT Spearman rho (price-down quintile index vs mean fwd_12h) = {rho_down:.4f}  (p={p_down:.4f})")

# ---------------------------------------------------------------------------
# 7. Decision rule (copied from cell_C4.5_rule.md, written before this code)
# ---------------------------------------------------------------------------
if up_min_n < MIN_CELL_N:
    verdict = "INCONCLUSIVE"
    reason = (f"price-up bucket min cell n = {up_min_n} < {MIN_CELL_N} -- at least one quintile is "
              f"too thin to trust its mean as an effect-size point.")
elif rho_up >= RHO_THRESHOLD:
    verdict = "SUPPORTED"
    reason = (f"price-up headline rho = {rho_up:.4f} >= {RHO_THRESHOLD} -- the effect is graded "
              f"across the OI-RoC distribution, not concentrated in one extreme quintile.")
else:
    verdict = "REFUTED"
    reason = (f"price-up headline rho = {rho_up:.4f} < {RHO_THRESHOLD} -- not monotonic across "
              f"quintiles, consistent with a tail-only or noisy effect.")

print()
print(f"VERDICT: {verdict}")
print(f"REASON: {reason}")

# ---------------------------------------------------------------------------
# Save tables reviewers can check numbers against.
# ---------------------------------------------------------------------------
up_tbl.assign(bucket="price_up").to_csv(
    r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C4.5_quintiles_price_up.csv",
    index=False)
down_tbl.assign(bucket="price_down").to_csv(
    r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C4.5_quintiles_price_down.csv",
    index=False)
summary = pd.DataFrame([
    {"bucket": "price_up (headline)", "rho": rho_up, "p_value": p_up, "min_cell_n": up_min_n},
    {"bucket": "price_down (context)", "rho": rho_down, "p_value": p_down, "min_cell_n": down_min_n},
])
summary.to_csv(
    r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C4.5_summary.csv",
    index=False)

# ---------------------------------------------------------------------------
# Plot -- headline result, titled with the takeaway and the number.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

ax = axes[0]
ax.bar(up_tbl["quintile"].astype(str), up_tbl["mean_fwd_12h_bp"], color="steelblue",
       yerr=up_tbl["se_bp"], capsize=4)
ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":")
ax.set_xlabel("24h OI-RoC quintile (1=most negative, 5=most positive)")
ax.set_ylabel("mean fwd-12h return (bp)")
ax.set_title(f"PRICE-UP (headline): rho={rho_up:.3f}, n_min={up_min_n:,}")

ax = axes[1]
ax.bar(down_tbl["quintile"].astype(str), down_tbl["mean_fwd_12h_bp"], color="darkorange",
       yerr=down_tbl["se_bp"], capsize=4)
ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":")
ax.set_xlabel("24h OI-RoC quintile (1=most negative, 5=most positive)")
ax.set_ylabel("mean fwd-12h return (bp)")
ax.set_title(f"PRICE-DOWN (context only): rho={rho_down:.3f}, n_min={down_min_n:,}")

fig.suptitle(
    f"C4.5: OI/price shape is {verdict} -- price-up quintile Spearman rho={rho_up:.3f} "
    f"(bar {RHO_THRESHOLD})",
    fontsize=11,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])

out_path = (r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots"
            r"\cell_C4.5_oi_roc_quintile_shape.png")
fig.savefig(out_path, dpi=130)
print(f"\nplot saved: {out_path}")
