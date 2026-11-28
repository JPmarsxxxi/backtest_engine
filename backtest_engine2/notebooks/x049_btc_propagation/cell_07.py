# =================================================================================================
# x049 CELL 7 — FIX: decay-first using ERA-SPECIFIC EXCESS (real minus that era's own placebo),
# not raw returns. Cell 6's raw-by-era numbers were contaminated by 2021's ambient alt bull market --
# exactly the confound the placebo exists to remove, just not applied per-era yet.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from cellplot import cellplot, PAL, GRAY

TOP5 = ["XLMUSDT", "ALGOUSDT", "HBARUSDT", "MATICUSDT", "ADAUSDT"]
rng2 = np.random.default_rng(99)
N_REPS3 = 60

eras = [("2020", "2020-01-01", "2020-12-31"), ("2021", "2021-01-01", "2021-12-31"),
        ("2022", "2022-01-01", "2022-12-31"), ("2023-Q1", "2023-01-01", "2023-03-19")]
event_dates = idx[real_anchor]

era_excess_rows = []
for name, start, end in eras:
    era_mask = (event_dates >= pd.Timestamp(start, tz="UTC")) & (event_dates <= pd.Timestamp(end, tz="UTC"))
    n_era = int(era_mask.sum())
    if n_era < 10:
        continue
    anchor_era = real_anchor[era_mask]

    real_ret = (vals[anchor_era + POST, :] / vals[anchor_era, :] - 1.0) * 1e4
    real_mean = pd.DataFrame(real_ret, columns=coins).mean()

    null_means = np.empty((N_REPS3, len(coins)))
    for rep in range(N_REPS3):
        lo = np.clip(anchor_era - WINDOW_H, PRE, n_hours - POST - 1)
        hi = np.clip(anchor_era + WINDOW_H, PRE, n_hours - POST - 1)
        placebo_pos = rng2.integers(lo, hi + 1)
        null_ret = (vals[placebo_pos + POST, :] / vals[placebo_pos, :] - 1.0) * 1e4
        null_means[rep] = null_ret.mean(axis=0)
    null_mean_era = null_means.mean(axis=0)
    null_std_era = null_means.std(axis=0)

    for j, c in enumerate(coins):
        if c in TOP5:
            excess = real_mean[c] - null_mean_era[j]
            z = excess / null_std_era[j] if null_std_era[j] > 0 else np.nan
            era_excess_rows.append({"era": name, "coin": c, "n": n_era, "excess_bp": excess, "z": z})

excess_era_df = pd.DataFrame(era_excess_rows)
piv = excess_era_df.pivot(index="coin", columns="era", values="excess_bp")[[e[0] for e in eras]].loc[TOP5]
piv_z = excess_era_df.pivot(index="coin", columns="era", values="z")[[e[0] for e in eras]].loc[TOP5]
print("Era-specific EXCESS (real minus that era's own placebo), bp:\n", piv.round(1).to_string())
print("\nSame, as z-scores (per-era null std):\n", piv_z.round(2).to_string())

def classify(row):
    vals_ = row.values.astype(float)
    signs = np.sign(vals_)
    if len(set(signs[signs != 0])) > 1:
        return "ALTERNATING (mixed sign across eras)"
    if abs(vals_[-1]) >= 0.5 * abs(vals_[0]):
        return "flat / strongest-recent-ish (survives)"
    return "decaying (weaker in later eras)"

print("\nCLASSIFICATION (decay-first, on EXCESS not raw):")
for c in TOP5:
    print(f"  {c:>10s}: {classify(piv.loc[c])}")

fig = go.Figure()
for i, c in enumerate(TOP5):
    fig.add_trace(go.Scatter(x=list(piv.columns), y=piv.loc[c], mode="lines+markers",
                              name=c, line=dict(color=PAL[i], width=2)))
fig.add_hline(y=0, line_dash="dash", line_color=GRAY)
fig.update_layout(title_text="x049 — decay-first, CORRECTED: era-specific excess over placebo (top-5 coins)",
                   xaxis_title="era", yaxis_title="excess bp (real - era placebo)", height=460)
fig.update_xaxes(type="category")
cellplot(fig, 7, "decay_first_corrected")
