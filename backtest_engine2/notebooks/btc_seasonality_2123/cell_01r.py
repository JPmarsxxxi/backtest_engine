# Cell 1r (REDO, capped at 2024-07-31; Cell 1 first run touched the sealed range) - EDA C1: data coverage + timestamp integrity for the 21-23 UTC window
# Decision rule (pre-committed): SUPPORTED if every year >=99% bars present, <=1% of days have a >2h gap
# inside 20:00-24:00 UTC, and >=99.9% of cross-checked hours match binance_hourly. REFUTED if any year
# <95% coverage in the window, or the cross-check peaks at a nonzero shift.
import sys; sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from cellplot import cellplot, PAL, GRAY, setup; setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
CAP = pd.Timestamp("2024-07-31 23:59:59", tz="UTC")   # _SEALED_HOLDOUT.md: Binance sealed from 2024-08-01

# --- what the columns ARE: Binance spot BTCUSDT trade-print CLOSES; open_time = bar start (UTC);
# --- close is the last trade before open_time+30m, so it is knowable at open_time+30m.
b30 = pd.read_parquet(f"{DATA}/btc_30m.parquet")
n_sealed = int((b30.open_time > CAP).sum()); b30 = b30[b30.open_time <= CAP]
print(f"sealed rows dropped at load, not inspected: {n_sealed}")
print("symbols:", b30.symbol.unique(), "| rows:", len(b30))
b30 = b30.sort_values("open_time")
print("duplicate open_times:", int(b30.open_time.duplicated().sum()),
      "| monotone after sort:", b30.open_time.is_monotonic_increasing)
b30 = b30.drop_duplicates("open_time").set_index("open_time")
print("range:", b30.index.min(), "->", b30.index.max())
print("off-grid stamps (not :00/:30):", int((~b30.index.minute.isin([0, 30])).sum()))

# --- coverage against the full 30-min grid
full = pd.date_range(b30.index.min(), b30.index.max(), freq="30min", tz="UTC")
present = pd.Series(full.isin(b30.index), index=full)
miss = ~present
yr = pd.Series(full.year, index=full)
cov_all = present.groupby(yr).mean() * 100
win = pd.Series((full.hour >= 20), index=full)              # bars opening 20:00..23:30 UTC
cov_win = present[win].groupby(yr[win]).mean() * 100

# --- longest consecutive missing run (hours) inside 20:00-24:00 UTC, per day
w = miss[win]
day = w.index.floor("D")
def longest_run(s):
    v = s.values.astype(int)
    best = cur = 0
    for x in v:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best * 0.5
runs = w.groupby(day).apply(longest_run)
days_gap2h = (runs > 2).groupby(runs.index.year).mean() * 100

tab = pd.DataFrame({"cov_all_%": cov_all.round(3), "cov_20-24UTC_%": cov_win.round(3),
                    "days_gap>2h_in_window_%": days_gap2h.round(2)})
print(tab.to_string())

# --- price at each :00 mark = close of the bar that opened 30 min earlier (knowable at :00)
px = b30["close"].copy()
px.index = px.index + pd.Timedelta("30min")                # index = moment the close is known
hourly_mine = px[px.index.minute == 0]

# --- cross-check vs the independently built hourly file: its bar opened h closes at h+1:00
h = pd.read_parquet(f"{DATA}/binance_hourly.parquet")
h = h[(h.symbol == "BTCUSDT") & (h.open_time <= CAP)].drop_duplicates("open_time").set_index("open_time")["close"].sort_index()
h_known = h.copy(); h_known.index = h_known.index + pd.Timedelta("1h")
print("hourly file range:", h_known.index.min(), "->", h_known.index.max(), "| n =", len(h_known))
shifts = [-2, -1, 0, 1, 2]                                 # hours; 0 = my convention
res = {}
for s in shifts:
    a = hourly_mine.copy()
    b = h_known.copy(); b.index = b.index + pd.Timedelta(hours=s)
    j = pd.concat([a.rename("mine"), b.rename("file")], axis=1, join="inner").dropna()
    res[s] = (np.isclose(j.mine, j.file, rtol=1e-9).mean() * 100, len(j))
xc = pd.DataFrame(res, index=["match_%", "n_hours"]).T
print("\ncross-check match rate by shift (hours) - peak should sit at 0:")
print(xc.round(3).to_string())

# --- verdict against the pre-committed rule
y_ok = bool((cov_all >= 99).all())
w_ok = bool((days_gap2h.mean() <= 1.0))
x_ok = bool(xc.loc[0, "match_%"] >= 99.9)
peak0 = bool(xc["match_%"].idxmax() == 0)
worst_win = cov_win.min()
print(f"\nevery-year coverage>=99%: {y_ok} | window gap>2h days<=1% overall: {w_ok} "
      f"(mean {days_gap2h.mean():.2f}%) | xcheck>=99.9%: {x_ok} | xcheck peaks at 0: {peak0} "
      f"| worst-year window coverage {worst_win:.2f}%")
if worst_win < 95 or not peak0:
    print("C1 -> REFUTED")
elif y_ok and w_ok and x_ok:
    print("C1 -> SUPPORTED")
else:
    print("C1 -> INCONCLUSIVE")

# --- plot: missing-bar % by year x UTC hour
mh = pd.DataFrame({"y": full.year, "h": full.hour, "m": miss.values.astype(float) * 100})
piv = mh.pivot_table(index="y", columns="h", values="m", aggfunc="mean")
cmap = LinearSegmentedColormap.from_list("gap", ["#f0efec", "#eda100", "#e34948"])
fig, ax = plt.subplots(figsize=(9.8, 4.3))
sns.heatmap(piv, cmap=cmap, vmin=0, vmax=max(1, piv.values.max()), ax=ax,
            cbar_kws={"label": "% of 30-min bars missing"}, linewidths=0.4, linecolor="#fcfcfb")
ax.axvline(20, color="#0b0b0b", lw=1); ax.axvline(24, color="#0b0b0b", lw=1)
ax.set_xlabel("hour of day (UTC)   |   black box = 20:00-24:00 window"); ax.set_ylabel("")
ax.set_title(f"Missing bars are {piv.values.max():.2f}% at worst; the 20-24 UTC window is "
             f"{'clean' if worst_win >= 99 else 'NOT clean'} in every year")
cellplot(fig, 1, "coverage_open_range")
