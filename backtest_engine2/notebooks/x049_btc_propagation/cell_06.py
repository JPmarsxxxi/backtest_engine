# =================================================================================================
# x049 CELL 6 — DECAY-FIRST BY ERA + THE OVERSHOOT-AND-SNAPBACK TEST
#
# (a) Decay-first: split the 425 events into eras (2020/2021/2022/2023-Q1), never pooled first.
#     Real strength minus placebo, per era, for the top-5 coins from Cell 5.
# (b) Overshoot test: does each coin's OWN drop into the event (h=-4 -> h=0) predict the SIZE of its
#     later excess bounce (h=+48)? Per-event, not per-coin-average -- a real within-coin regression.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cellplot import cellplot, PAL, GRAY, DIV

TOP5 = ["XLMUSDT", "ALGOUSDT", "HBARUSDT", "MATICUSDT", "ADAUSDT"]

# --- (a) decay-first by era ------------------------------------------------------------------------
event_dates = idx[real_anchor]
eras = [("2020", "2020-01-01", "2020-12-31"), ("2021", "2021-01-01", "2021-12-31"),
        ("2022", "2022-01-01", "2022-12-31"), ("2023-Q1", "2023-01-01", "2023-03-19")]

era_rows = []
for name, start, end in eras:
    era_mask = (event_dates >= pd.Timestamp(start, tz="UTC")) & (event_dates <= pd.Timestamp(end, tz="UTC"))
    n_era = era_mask.sum()
    if n_era < 10:
        for c in TOP5:
            era_rows.append({"era": name, "coin": c, "n": n_era, "avg_h48_bp": np.nan})
        continue
    anchor_era = real_anchor[era_mask]
    anchor_px_e = vals[anchor_era, :]
    px_h48 = vals[anchor_era + POST, :]
    ret_h48 = (px_h48 / anchor_px_e - 1.0) * 1e4
    ret_df = pd.DataFrame(ret_h48, columns=coins)
    for c in TOP5:
        era_rows.append({"era": name, "coin": c, "n": int(n_era), "avg_h48_bp": ret_df[c].mean()})

era_df = pd.DataFrame(era_rows).pivot(index="coin", columns="era", values="avg_h48_bp")
era_df = era_df[[e[0] for e in eras]].loc[TOP5]
print("Decay-first: avg h=+48h return (bp, RAW not placebo-adjusted) by era, top-5 coins:\n",
      era_df.round(1).to_string())
n_by_era = pd.DataFrame(era_rows).pivot(index="coin", columns="era", values="n")[[e[0] for e in eras]].loc[TOP5[0]]
print(f"\nn events per era: {n_by_era.to_dict()}")

# --- (b) overshoot-and-snapback: per-event regression -----------------------------------------------
pre4_idx = list(offsets).index(-4)
h0_idx = list(offsets).index(0)
h48_idx2 = list(offsets).index(POST)

drop_into_event = (event_matrix[:, h0_idx, :] - event_matrix[:, pre4_idx, :]) * 1e4  # (n_events, n_coins)
bounce_after = event_matrix[:, h48_idx2, :] * 1e4  # relative to anchor already

print("\nOvershoot test: correlation(drop INTO event, bounce AFTER event), per coin, n=425 events:")
corr_rows = []
for j, c in enumerate(coins):
    x, y = drop_into_event[:, j], bounce_after[:, j]
    ok = np.isfinite(x) & np.isfinite(y)
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    corr_rows.append({"coin": c, "corr_drop_vs_bounce": r})
corr_df = pd.DataFrame(corr_rows).set_index("coin").sort_values("corr_drop_vs_bounce")
print(corr_df.round(3).to_string())
print("\n(negative correlation = bigger drop into the event -> bigger bounce after = overshoot story;"
      " near-zero = no relationship)")

fig = make_subplots(rows=1, cols=2, subplot_titles=("Decay-first: avg h+48h return by era, top-5",
                                                       "Overshoot test: corr(drop-into-event, bounce-after)"))
for i, c in enumerate(TOP5):
    fig.add_trace(go.Scatter(x=[e[0] for e in eras], y=era_df.loc[c], mode="lines+markers",
                              name=c, line=dict(color=PAL[i], width=2)), row=1, col=1)
fig.update_xaxes(type="category", row=1, col=1)

fig.add_trace(go.Bar(x=corr_df.index, y=corr_df["corr_drop_vs_bounce"], marker_color=PAL[0],
                      showlegend=False), row=1, col=2)
fig.add_hline(y=0, line_dash="dash", line_color=GRAY, row=1, col=2)
fig.update_layout(title_text="x049 — decay-first by era + overshoot-and-snapback test", height=480)
cellplot(fig, 6, "decay_and_overshoot")
