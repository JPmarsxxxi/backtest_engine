# Cell 4 - M1 (mechanism branch): did the 21-23 UTC drift MOVE to another hour after the ETF launch? TRAIN only.
# Decision rule (pre-committed): MIGRATED if a nearby hour (17-20 or 23-02) gains post-vs-pre with best-of-24 adjusted p<=0.10
# AND its own post-ETF excess >0. FADED if not migrated but hour 21 or 22 LOSES with adjusted p<=0.10. INCONCLUSIVE otherwise.
import sys; sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from cellplot import cellplot, PAL, GRAY, DIV, setup; setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
TRAIN_END = pd.Timestamp("2023-06-30 23:59:59", tz="UTC")   # SPLITS.md: VAL 2023-07-01+ reserved, SEALED 2024-08-01+
b30 = pd.read_parquet(f"{DATA}/btc_30m.parquet").drop_duplicates("open_time").sort_values("open_time")
b30 = b30[b30.open_time <= TRAIN_END].set_index("open_time")
print("data capped at", b30.index.max())
px = b30["close"].copy(); px.index = px.index + pd.Timedelta("30min")
hourly = px[px.index.minute == 0]
grid = pd.date_range(hourly.index.min().ceil("D"), hourly.index.max(), freq="1h", tz="UTC")
lp = np.log(hourly.reindex(grid))
fwd = lp.shift(-1) - lp                                                   # 1h return starting at each :00
df = fwd.to_frame("r"); df["d"] = df.index.floor("D"); df["h"] = df.index.hour
H = (df.pivot(index="d", columns="h", values="r") * 1e4).dropna()         # day x start-hour, bp
E = H.sub(H.mean(axis=1), axis=0)                                          # excess of each hour vs that day's average hour
ETF = pd.Timestamp("2021-10-18", tz="UTC")
post_m = (E.index >= ETF); pre_m = ~post_m
n_pre, n_post = int(pre_m.sum()), int(post_m.sum())
print(f"days: {len(E)} | pre-ETF {n_pre} | post-ETF {n_post}")

A = E.values
def tvec(a, c):                                    # post minus pre, Welch t, per hour
    d = a.mean(0) - c.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + c.var(0, ddof=1) / len(c))
    return d, d / se, se
D, T, SE = tvec(A[post_m], A[pre_m])
res = pd.DataFrame({"pre_excess": A[pre_m].mean(0), "post_excess": A[post_m].mean(0), "change": D, "se": SE, "t": T}, index=E.columns)

# ---- best-of-24 adjusted null: shuffle pre/post labels across days
rng = np.random.default_rng(20260924)
B = 5000; maxabs = np.empty(B)
for b in range(B):
    p = rng.permutation(len(A))
    _, t, _ = tvec(A[p[:n_post]], A[p[n_post:]])
    maxabs[b] = np.abs(t).max()
res["p_adj"] = [(maxabs >= abs(t)).mean() for t in T]
print(f"\nbest-of-24 luck threshold on |t|: 90th pct = {np.quantile(maxabs, .90):.2f}, 95th pct = {np.quantile(maxabs, .95):.2f}")
print("\n1h excess by START hour (bp): pre-ETF vs post-ETF, change = post - pre")
print(res.round(2).to_string())

top = lambda col: ", ".join(f"{int(h)}h ({v:+.1f})" for h, v in res[col].nlargest(3).items())
print(f"\ntop-3 hours pre-ETF : {top('pre_excess')}")
print(f"top-3 hours post-ETF: {top('post_excess')}")
print(f"hour 21: {res.loc[21,'pre_excess']:+.1f} -> {res.loc[21,'post_excess']:+.1f} (change {res.loc[21,'change']:+.1f}, adj p {res.loc[21,'p_adj']:.3f})")
print(f"hour 22: {res.loc[22,'pre_excess']:+.1f} -> {res.loc[22,'post_excess']:+.1f} (change {res.loc[22,'change']:+.1f}, adj p {res.loc[22,'p_adj']:.3f})")

# ---- verdict vs pre-committed rule
near = [17, 18, 19, 20, 23, 0, 1, 2]
gain = [h for h in near if res.loc[h, "change"] > 0 and res.loc[h, "p_adj"] <= 0.10 and res.loc[h, "post_excess"] > 0]
lost = [h for h in (21, 22) if res.loc[h, "change"] < 0 and res.loc[h, "p_adj"] <= 0.10]
verdict = "MIGRATED" if gain else ("FADED (no migration)" if lost else "INCONCLUSIVE")
print(f"\nnearby gainers passing the rule: {gain} | hour 21/22 losses passing the rule: {lost}")
print(f"M1 -> {verdict}")

# ---- plot: year x start-hour heatmap of excess (descriptive)
E2 = E.copy(); E2["y"] = E2.index.year
piv = E2.groupby("y").mean()
cmap = LinearSegmentedColormap.from_list("div", DIV)
vmax = float(np.nanpercentile(np.abs(piv.values), 98))
fig, ax = plt.subplots(figsize=(9.8, 4.4))
sns.heatmap(piv, cmap=cmap, center=0, vmin=-vmax, vmax=vmax, ax=ax, cbar_kws={"label": "1h excess vs average hour (bp)"},
            linewidths=0.4, linecolor="#fcfcfb")
ax.add_patch(Rectangle((21, 0), 2, len(piv), fill=False, ec="#0b0b0b", lw=1.4))
ax.set_xlabel("1-hour window START hour (UTC)   |   black box = the paper's 21:00-23:00 hours"); ax.set_ylabel("")
ttl = {"MIGRATED": "the drift moved to a nearby hour", "FADED (no migration)": "the drift faded without moving",
       "INCONCLUSIVE": "no adjusted change in any hour (power is thin)"}[verdict]
ax.set_title(f"M1: {ttl}; hours 21-22 went {res.loc[21,'pre_excess']+res.loc[22,'pre_excess']:+.1f} -> {res.loc[21,'post_excess']+res.loc[22,'post_excess']:+.1f} bp (pre -> post ETF)")
cellplot(fig, 4, "m1_hour_by_year_heatmap")
