"""Poker lens, F1/F3: the seat, not just the table.

p05 priced each table on a DAILY move against a session-median rake. But you choose the
hour you sit down. Here the cost and the opportunity are measured at the SAME hour:
    capture(pair, hour) = 5 * rake(hour) / hourly sigma(hour)
Rake is measured (FTMO ticks); hourly sigma is measured on the M15 panel.
Caveat carried from [[fx-microstructure-facts]]: the spread profile is UTC-binned and the
spread clock is NY-anchored, so a DST shift blurs a bin. The profile was taken in one
short window, so it is internally consistent - do not extrapolate it across a DST change.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMM_PER_LOT_RT = 5.0
specs = pd.read_parquet("data/ftmo_specs.parquet")
px = dict(zip(specs.symbol, specs.price))
_d = pd.read_parquet("data/ftmo_daily.parquet").sort_values("date")
_last = _d.groupby("symbol").close.last()
for k, v in list(px.items()):
    if (not np.isfinite(v)) or v == 0: px[k] = float(_last.get(k, np.nan))
def usd_rate(b):
    if b == "USD": return 1.0
    if f"{b}USD" in px: return px[f"{b}USD"]
    if f"USD{b}" in px: return 1.0 / px[f"USD{b}"]
    return np.nan

prof = pd.read_parquet("data/ftmo_spread_profile.parquet")
mid = pd.read_parquet("data/fx_wide_m15.parquet")
mid.index = pd.to_datetime(mid.index) if not isinstance(mid.index, pd.DatetimeIndex) else mid.index
print("M15 panel:", mid.shape, mid.index.min(), "->", mid.index.max())
mid = mid[mid.index >= "2022-01-01"]

r15 = np.log(mid).diff()
hour = r15.index.hour
# hourly sigma in bp: 4 x M15 bars, variance adds
sig_h = r15.groupby(hour).std() * np.sqrt(4) * 1e4

rows = []
for pair in prof.pair.unique():
    col = pair if pair in sig_h.columns else pair.lower()
    if col not in sig_h.columns: continue
    comm = COMM_PER_LOT_RT / (100000.0 * usd_rate(pair[:3])) * 1e4
    p = prof[prof.pair == pair].set_index("hour")
    for h in range(24):
        if h not in p.index or not np.isfinite(sig_h[col].get(h, np.nan)): continue
        rake = 2 * float(p.loc[h, "med_half_bp"]) + comm
        rows.append(dict(pair=pair, hour=h, rake_bp=rake, sig_bp=float(sig_h[col][h]),
                         capture=5 * rake / float(sig_h[col][h]) * 100))
t = pd.DataFrame(rows)
t.to_csv("lens_poker/p06_seat.csv", index=False)

piv = t.pivot(index="pair", columns="hour", values="capture")
best = t.loc[t.groupby("pair").capture.idxmin()].set_index("pair")
worst = t.loc[t.groupby("pair").capture.idxmax()].set_index("pair")
out = pd.DataFrame({"best_hour": best.hour, "best_capture": best.capture,
                    "worst_hour": worst.hour, "worst_capture": worst.capture,
                    "median_capture": t.groupby("pair").capture.median()})
out["seat_worth_x"] = out.worst_capture / out.best_capture
out = out.sort_values("best_capture")
print("\n=== the seat: same table, best vs worst hour (capture % of an HOUR's move to clear 5x) ===")
print(out.round(2).to_string())

fig, ax = plt.subplots(figsize=(13, 8))
order = out.index
im = ax.imshow(piv.loc[order].values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=120)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
ax.set_xticks(range(24)); ax.set_xticklabels(range(24), fontsize=8)
ax.set_xlabel("hour (UTC)"); ax.set_title(
    "The cheap seats: % of that hour's move a signal must capture to clear 5x cost\n"
    "green = playable, red = unplayable at any skill (rake = measured FTMO spread + commission)")
plt.colorbar(im, label="capture % needed"); plt.tight_layout()
plt.savefig("lens_poker/p06_seat.png", dpi=115)
