# Cell 9 — Holding-period PROFILE (descriptive, Step 5 "insensitive to parameter changes?"), TRAIN only
# Stage 6. Diagnostics · Depends on: Cells 1-3. User 2026-10-04: the 24h hold was inherited (EDA daily framing, Step 2), never
# measured -> describe the average path 0..72h after each H7 entry. NOT a parameter search: no hold is "chosen" here; any new
# hold rule would need its own pre-registration (VAL is spent; only SEALED remains).
# Per position (coin c, entry stamp E = 00:00 UTC, k = 0): gross_h = (p[E+h] / p[E] - 1) in bp, h = 1..72; missing hour = NaN.
# Cost_h (LOW) = half at E + half at E+h + 6.5 commission + 8.22 bp x FTMO rollover multipliers crossed in (E, E+h].
# Positions whose 72h window passes TRAIN end are dropped.
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.dirname(ROOT)]
os.chdir(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from cellplot import cellplot, setup, PAL, GRAY  # noqa: E402
from eda02_costs import rollover_stamps  # noqa: E402
from eda02_strategies import btc_wild, daily_panel, h7_weights_table  # noqa: E402

setup()
START, END = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC")
H = 72
prices = pd.read_parquet("prices_close_stamped.parquet")
lo = pd.read_parquet("half_spread_bp_hourly_LOW.parquet")
idx = prices.index
r = daily_panel(prices)["r"]
W = h7_weights_table(r)
wild = btc_wild(prices)
ent = W.stack()
ent = ent[ent > 0]
roll = rollover_stamps(idx)
SW = 1e4 * 0.30 / 365

rows = []
for (E, c), w in ent.items():
    if E < START or E + pd.Timedelta(hours=H) > END or E not in idx or np.isnan(prices.at[E, c]):
        continue
    ts = E + pd.to_timedelta(np.arange(1, H + 1), "h")
    p = prices[c].reindex(ts).to_numpy()
    g = (p / prices.at[E, c] - 1) * 1e4
    half_out = lo[c].reindex(ts).to_numpy()
    nights = np.cumsum(roll.reindex(ts).fillna(0).to_numpy())
    cost = lo.at[E, c] + half_out + 6.5 + SW * nights
    n_day = int((W.loc[E] > 0).sum())
    rows.append((E, c, n_day, bool(wild.get(E, False)), g, g - cost, nights))
n = len(rows)
G = np.vstack([x[4] for x in rows])
N = np.vstack([x[5] for x in rows])
Nt = np.vstack([x[6] for x in rows])
meta = pd.DataFrame([(x[0], x[1], x[2], x[3]) for x in rows], columns=["E", "coin", "n_day", "wild"])
wt = 1.0 / meta.n_day.to_numpy()                                   # day-weighted: what the equal-weight account feels


def prof(mask, M, weights=None):
    X = M[mask]
    if weights is None:
        m = np.nanmean(X, axis=0)
        s = np.nanstd(X, axis=0, ddof=1)
        k = np.sum(~np.isnan(X), axis=0)
        return m, m / s * np.sqrt(k), k
    w = weights[mask][:, None] * ~np.isnan(X)
    return np.nansum(X * w, axis=0) / w.sum(axis=0), None, None


all_ = np.ones(n, bool)
gm, gt, gk = prof(all_, G)
nm, nt, _ = prof(all_, N)
gw, _, _ = prof(all_, G, wt)
nw, _, _ = prof(all_, N, wt)
wm, _, _ = prof(meta.wild.to_numpy(), N)
cm, _, _ = prof(~meta.wild.to_numpy(), N)
sw_hours = [h for h in range(1, H + 1) if Nt[:, h - 1].mean() > Nt[:, h - 2].mean() + 0.3] if H > 1 else []

show = [1, 2, 3, 4, 6, 8, 12, 16, 20, 21, 22, 23, 24, 30, 36, 48, 60, 72]
tab = pd.DataFrame({"h": show, "positions": [int(gk[h - 1]) for h in show],
                    "gross_bp": [gm[h - 1] for h in show], "t_gross": [gt[h - 1] for h in show],
                    "avg_swap_nights": [Nt[:, h - 1].mean() for h in show],
                    "net_lo_bp": [nm[h - 1] for h in show], "t_net": [nt[h - 1] for h in show],
                    "net_day_weighted": [nw[h - 1] for h in show],
                    "net_wild": [wm[h - 1] for h in show], "net_calm": [cm[h - 1] for h in show]}).set_index("h")
pd.set_option("display.width", 220)
print(f"H7 PATH AFTER ENTRY - {n} positions (k=0, all 10, TRAIN, full 72h inside TRAIN). bp, mean per position.")
print(tab.round(1).to_string())
print(f"\nwhere the average swap step happens (hours after 00:00 UTC entry): around h = {sw_hours[:6]} ...")
for name, m in (("gross", gm), ("net LOW", nm), ("net day-weighted", nw), ("net wild", wm), ("net calm", cm)):
    print(f"  {name:17s}: peak at h = {int(np.nanargmax(m)) + 1:2d} ({np.nanmax(m):+.1f} bp); at 24h {m[23]:+.1f}; at 72h {m[71]:+.1f}")
tab.to_csv("cell_09_hold_profile.csv")

import matplotlib.pyplot as plt  # noqa: E402
h = np.arange(1, H + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].plot(h, gm, color=GRAY, lw=1.3, label="gross")
axes[0].plot(h, nm, color=PAL[0], lw=1.6, label="net LOW (per position)")
axes[0].plot(h, nw, color=PAL[5], lw=1.3, ls="--", label="net LOW (day-weighted)")
axes[1].plot(h, wm, color=PAL[2], lw=1.6, label="net LOW, wild regime")
axes[1].plot(h, cm, color=PAL[1], lw=1.6, label="net LOW, calm regime")
for ax in axes:
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(24, color=GRAY, lw=0.7, ls=":")
    for s in sw_hours[:3]:
        ax.axvline(s, color=PAL[5], lw=0.5, alpha=0.4)
    ax.set_xlabel("hours after entry (00:00 UTC)")
    ax.legend(frameon=False, fontsize=8)
axes[0].set_ylabel("bp per position")
axes[0].set_title("average H7 path (dotted = today's 24h exit; thin red = swap charge)", loc="left", fontsize=9)
axes[1].set_title("same, by regime at entry", loc="left", fontsize=9)
fig.suptitle("Cell 9 — H7 holding-period profile, TRAIN (descriptive, nothing chosen)", x=0.01, ha="left", fontsize=11,
             fontweight="bold")
fig.tight_layout()
cellplot(fig, 9, "hold_profile")
