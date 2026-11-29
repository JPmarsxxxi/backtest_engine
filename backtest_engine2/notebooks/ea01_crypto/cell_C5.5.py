"""
cell_C5.5 -- EDA: C5 mechanism's side bet.

Sub-claim (SUBCLAIMS.md, row C5.5):
If "resting liquidity not yet absorbed" is the mechanism, the effect should be weaker when
contemporaneous `v` (volume) is unusually high (more liquidity present to absorb the imbalance
immediately). Falsified if effect size does not shrink in the high-volume tercile relative to the
low-volume tercile.

Rule pre-registered in cell_C5.5_rule.md before this file was written.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "notebooks/ea01_crypto"
CELL = "C5.5"

EXPLORE_START = pd.Timestamp("2020-09-01", tz="UTC")
EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")   # explore is 2020-09-01 -> 2022-12-31 inclusive

HORIZONS = {"5min": 1, "15min": 3, "30min": 6, "60min": 12}   # C5's own pre-registered grid
MIN_PERIODS_Q = 7000          # ~29 days of non-missing 5-min bars, same warm-up as cell_C5.4
MIN_TERCILE_N = 1000
Z_BAR = 1.5                    # same threshold SUBCLAIMS.md uses for sibling interaction rows C1.7/C3.4

# ---------------------------------------------------------------------------
# 1. Load -- everything through the guard. Raw ratio + contemporaneous volume.
# ---------------------------------------------------------------------------
df = G.panel("btcusdt", RUN, CELL, cols=["sum_taker_long_short_vol_ratio", "v"], with_funding=False)
df = df[(df.index >= EXPLORE_START) & (df.index < EXPLORE_END)]
print("explore rows:", len(df), " span:", df.index.min(), "->", df.index.max())

ratio = df["sum_taker_long_short_vol_ratio"].astype(float)
vol = df["v"].astype(float)
print(f"ratio coverage in explore: {ratio.notna().mean()*100:.2f}%")
print(f"v coverage in explore: {vol.notna().mean()*100:.2f}%")

# ---------------------------------------------------------------------------
# 2. Point-in-time tercile labels on v's own non-missing sequence, via
#    expanding quantile thresholds (1/3, 2/3), no lookahead -- same PIT
#    convention cell_C5.4 used for ratio deciles, applied here to v.
# ---------------------------------------------------------------------------
vol_nm = vol.dropna()
q_low = vol_nm.expanding(min_periods=MIN_PERIODS_Q).quantile(1 / 3)
q_high = vol_nm.expanding(min_periods=MIN_PERIODS_Q).quantile(2 / 3)

low_mask_nm = vol_nm <= q_low
high_mask_nm = vol_nm > q_high
valid_nm = q_low.notna() & q_high.notna()

tercile = pd.Series(np.nan, index=vol_nm.index)
tercile[valid_nm & low_mask_nm] = 0.0   # low-volume tercile
tercile[valid_nm & high_mask_nm] = 2.0  # high-volume tercile
# middle tercile (valid_nm & ~low & ~high) left as NaN -- not used in this comparison

tercile = tercile.reindex(df.index)
print("tercile labels: low n =", int((tercile == 0.0).sum()),
      " high n =", int((tercile == 2.0).sum()),
      " (middle/unlabeled dropped from comparison)")

df = df.assign(vol_tercile=tercile)

# ---------------------------------------------------------------------------
# 3. Spearman rho(ratio, fwd) separately in low-vol and high-vol tercile
#    subsamples, at each of the 4 pre-registered horizons. Fisher z-test for
#    the difference between the two (signed) correlations.
# ---------------------------------------------------------------------------
from scipy import stats as sps


def spearman_rho(x, y):
    rho, p = sps.spearmanr(x, y)
    return rho, p


def fisher_z_diff(r1, n1, r2, n2):
    z1 = np.arctanh(r1)
    z2 = np.arctanh(r2)
    se = np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    return (z1 - z2) / se


results = []
for label, hz in HORIZONS.items():
    fwd = G.forward_return(df, "bar_close", "bar_close", hz, RUN, CELL, entry_lag=1)
    both = pd.concat([ratio.reindex(df.index), df["vol_tercile"], fwd], axis=1).dropna(
        subset=["sum_taker_long_short_vol_ratio", "vol_tercile", fwd.name])
    both.columns = ["ratio", "tercile", "fwd"]

    low = both[both["tercile"] == 0.0]
    high = both[both["tercile"] == 2.0]
    n_low, n_high = len(low), len(high)

    trustworthy = (n_low >= MIN_TERCILE_N) and (n_high >= MIN_TERCILE_N)

    if trustworthy:
        rho_low, p_low = spearman_rho(low["ratio"].values, low["fwd"].values)
        rho_high, p_high = spearman_rho(high["ratio"].values, high["fwd"].values)
        z_diff = fisher_z_diff(rho_low, n_low, rho_high, n_high)
        shrinks = abs(rho_high) < abs(rho_low)
        meaningful_shrink = shrinks and (abs(z_diff) >= Z_BAR)
    else:
        rho_low = rho_high = p_low = p_high = z_diff = np.nan
        shrinks = meaningful_shrink = False

    results.append({
        "horizon": label, "bars": hz,
        "n_low": n_low, "n_high": n_high,
        "rho_low": rho_low, "rho_high": rho_high,
        "abs_rho_low": abs(rho_low) if trustworthy else np.nan,
        "abs_rho_high": abs(rho_high) if trustworthy else np.nan,
        "p_low": p_low, "p_high": p_high,
        "z_diff": z_diff,
        "shrinks": shrinks,
        "meaningful_shrink (|z|>=1.5)": meaningful_shrink,
        "trustworthy": trustworthy,
    })

res_df = pd.DataFrame(results)
print("\n=== C5.5 result table (explore, BTC, raw ratio, low-vol vs high-vol tercile) ===")
print(res_df.to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Verdict -- OR-across-the-curve for supported, AND-across-the-curve for
#    refuted, per cell_C5.5_rule.md (no single pre-registered headline
#    horizon exists for C5's sweep).
# ---------------------------------------------------------------------------
trustworthy_rows = res_df[res_df["trustworthy"]]
if len(trustworthy_rows) == 0:
    verdict = "INCONCLUSIVE"
    supporting_horizons = []
    reason = "No horizon has n>=1,000 in both tercile subsamples -- tercile comparison untrustworthy everywhere."
elif trustworthy_rows["meaningful_shrink (|z|>=1.5)"].any():
    verdict = "SUPPORTED"
    supporting_horizons = trustworthy_rows.loc[
        trustworthy_rows["meaningful_shrink (|z|>=1.5)"], "horizon"].tolist()
    reason = (f"Effect size (|rho|) shrinks in the high-volume tercile with |z_diff|>=1.5 at "
              f"horizon(s) {supporting_horizons} (of {len(trustworthy_rows)} trustworthy horizons).")
else:
    verdict = "REFUTED"
    supporting_horizons = []
    grows_sig = trustworthy_rows[(~trustworthy_rows["shrinks"]) & (trustworthy_rows["z_diff"].abs() >= Z_BAR)]
    if len(grows_sig) == len(trustworthy_rows):
        reason = (f"At every one of the {len(trustworthy_rows)} trustworthy horizon(s), |rho| is "
                  f"LARGER (not smaller) in the high-volume tercile than the low-volume tercile, and "
                  f"the difference clears |z_diff|>=1.5 at all of them "
                  f"(z_diff range {trustworthy_rows['z_diff'].min():.2f} to "
                  f"{trustworthy_rows['z_diff'].max():.2f}) -- the effect grows significantly with "
                  f"volume, the opposite of the mechanism's prediction.")
    else:
        reason = (f"At every one of the {len(trustworthy_rows)} trustworthy horizon(s), the effect "
                  f"either does not shrink in the high-volume tercile, or an apparent shrink has "
                  f"|z_diff|<1.5 (indistinguishable from noise).")

print(f"\nVerdict per pre-registered rule (full 4-horizon curve): {verdict}")
print(f"REASON: {reason}")

res_df.to_csv(f"{RUN}/cell_{CELL}_results.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Plot -- |rho| by tercile, one bar-pair per horizon, titled with the
#    takeaway and the number.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(len(HORIZONS))
width = 0.35

abs_low = res_df["abs_rho_low"].values
abs_high = res_df["abs_rho_high"].values

bars_low = ax.bar(x - width / 2, abs_low, width, label="low-volume tercile", color="#1f77b4")
bars_high = ax.bar(x + width / 2, abs_high, width, label="high-volume tercile", color="#d62728")

for i, row in res_df.iterrows():
    if row["trustworthy"]:
        marker = "*" if row["meaningful_shrink (|z|>=1.5)"] else ""
        ax.text(i, max(row["abs_rho_low"], row["abs_rho_high"]) + 0.0005,
                f"z={row['z_diff']:.2f}{marker}", ha="center", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(list(HORIZONS.keys()))
ax.set_ylabel("|Spearman rho| (ratio vs forward return)")
ax.legend()

verdict_lower = verdict.lower()
if verdict == "SUPPORTED":
    headline_bit = f"shrinks with |z|>=1.5 at {supporting_horizons}"
elif verdict == "REFUTED":
    if not trustworthy_rows["shrinks"].any():
        headline_bit = (f"effect GROWS w/ volume at 4/4 horizons (z={trustworthy_rows['z_diff'].min():.2f}"
                        f"-{trustworthy_rows['z_diff'].max():.2f}), opposite of mechanism")
    else:
        headline_bit = "no horizon clears |z|>=1.5 shrink"
else:
    headline_bit = "no trustworthy horizon"
ax.set_title(f"C5.5 {verdict_lower}: {headline_bit}\n(|rho| ratio-vs-fwd-return, BTC, explore, by volume tercile)",
             fontsize=9)

plt.tight_layout()
plot_path = f"{RUN}/plots/cell_{CELL}_effect_by_volume_tercile.png"
plt.savefig(plot_path, dpi=140)
print("\nsaved plot:", plot_path)
