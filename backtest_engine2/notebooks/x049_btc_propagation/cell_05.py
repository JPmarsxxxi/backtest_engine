# =================================================================================================
# x049 CELL 5 — IS THE EXCESS SIGNIFICANT, AND IS IT JUST BETA-AMPLIFIED BTC?
#
# (a) Redo the placebo with 100 reps (up from 20) to get a stable null distribution, then z-score
#     the real result against it (permutation-style: how unusual is the real mean vs 100 draws of
#     "mean over 425 similarly-timed random events").
# (b) Beta check: does each coin's excess (real - placebo) at h=+48h scale with its own historical
#     beta to BTC, applied to BTC's OWN excess? If actual >> beta-predicted, that's the real residual.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY, DIV

rng = np.random.default_rng(7)
N_REPS2 = 100

null_paths2 = np.empty((N_REPS2, len(offsets), len(coins)))
for rep in range(N_REPS2):
    lo = np.clip(real_anchor - WINDOW_H, PRE, n_hours - POST - 1)
    hi = np.clip(real_anchor + WINDOW_H, PRE, n_hours - POST - 1)
    placebo_pos = rng.integers(lo, hi + 1)
    anchor_px_p = vals[placebo_pos, :]
    mat = np.empty((len(placebo_pos), len(offsets), len(coins)))
    for j, off in enumerate(offsets):
        mat[:, j, :] = vals[placebo_pos + off, :] / anchor_px_p - 1.0
    null_paths2[rep] = np.nanmean(mat, axis=0) * 1e4

h48_idx = list(offsets).index(POST)
null_h48 = null_paths2[:, h48_idx, :]  # (100, n_coins)
null_mean = null_h48.mean(axis=0)
null_std = null_h48.std(axis=0)
real_h48 = avg_df.loc[POST].values
z = (real_h48 - null_mean) / null_std

sig_df = pd.DataFrame({"real": real_h48, "null_mean": null_mean, "null_std": null_std,
                        "excess": real_h48 - null_mean, "z": z}, index=coins).sort_values("z")
print("Significance of real-vs-placebo excess at h=+48h (100-rep null):\n", sig_df.round(2).to_string())

# --- beta-amplification check --------------------------------------------------------------------
btc_ret = wide["BTCUSDT"].pct_change().dropna()
betas = {}
for c in coins:
    r = wide[c].pct_change().dropna()
    common = btc_ret.index.intersection(r.index)
    cov = np.cov(r.loc[common], btc_ret.loc[common])
    betas[c] = cov[0, 1] / cov[1, 1]
beta_s = pd.Series(betas)

btc_excess = sig_df.loc["BTCUSDT", "excess"]
beta_predicted = beta_s * btc_excess
residual = sig_df["excess"] - beta_predicted

beta_df = pd.DataFrame({"beta_to_btc": beta_s, "actual_excess": sig_df["excess"],
                         "beta_predicted_excess": beta_predicted, "residual": residual,
                         "z": sig_df["z"]}).sort_values("residual")
print(f"\nBTC's own excess (real-placebo) at h=+48h: {btc_excess:+.1f}bp\n")
print("Beta-amplification check (is the excess just beta x BTC's own bounce, or more?):\n",
      beta_df.round(2).to_string())

fig = go.Figure()
fig.add_trace(go.Scatter(x=beta_df["beta_predicted_excess"], y=beta_df["actual_excess"],
                          mode="markers+text", text=beta_df.index, textposition="top center",
                          marker=dict(size=9, color=beta_df["z"], colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]],
                                      cmid=0, showscale=True, colorbar=dict(title="z-score"))))
lims = [min(beta_df["beta_predicted_excess"].min(), beta_df["actual_excess"].min()) - 10,
        max(beta_df["beta_predicted_excess"].max(), beta_df["actual_excess"].max()) + 10]
fig.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(color=GRAY, dash="dash"),
                          name="actual == beta-predicted"))
fig.update_layout(title_text="x049 — actual excess vs beta-predicted excess (points ABOVE the line beat beta alone)",
                   xaxis_title="beta-predicted excess (bp)", yaxis_title="actual excess (bp)",
                   height=520, showlegend=False)
cellplot(fig, 5, "beta_check")
