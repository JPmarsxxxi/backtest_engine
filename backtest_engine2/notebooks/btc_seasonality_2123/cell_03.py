# Cell 3 - EDA C3 (decay-first gate) on TRAIN only: does the 21->23 UTC excess survive era by era and through the ETF era?
# Decision rule (pre-committed): SUPPORTED if post-ETF excess >0 and >=50% of pre-ETF excess, decay slope one-sided p>0.10,
# and >=5 of 7 eras positive. REFUTED if post-ETF <=0, or (slope p<=0.10 and post<50% of pre), or <=3 of 7 eras positive.
import sys; sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from cellplot import cellplot, PAL, GRAY, setup; setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
TRAIN_END = pd.Timestamp("2023-06-30 23:59:59", tz="UTC")   # SPLITS.md: VAL 2023-07-01+ reserved, SEALED 2024-08-01+
b30 = pd.read_parquet(f"{DATA}/btc_30m.parquet").drop_duplicates("open_time").sort_values("open_time")
b30 = b30[b30.open_time <= TRAIN_END].set_index("open_time")
print("data capped at", b30.index.max())
px = b30["close"].copy(); px.index = px.index + pd.Timedelta("30min")
hourly = px[px.index.minute == 0]
grid = pd.date_range(hourly.index.min().ceil("D"), hourly.index.max(), freq="1h", tz="UTC")
lp = np.log(hourly.reindex(grid))
fwd = lp.shift(-2) - lp
df = fwd.to_frame("r"); df["d"] = df.index.floor("D"); df["h"] = df.index.hour
W = (df.pivot(index="d", columns="h", values="r") * 1e4).dropna()        # same 2h-window matrix as Cell 2r
e = (W[21] - W.mean(axis=1)).rename("excess")                             # daily excess of the 21-23 window vs average window
print(f"days: {len(e)} | {e.index.min().date()} -> {e.index.max().date()} | mean excess {e.mean():.2f} bp | sd {e.std():.1f} bp")

def row(mask, name):
    x = e[mask]; n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    return dict(era=name, n_days=n, excess_bp=m, se_bp=se, t=m / se, ci_lo=m - 1.96 * se, ci_hi=m + 1.96 * se)

yrs = [(2017, "2017 (Aug-Dec)"), (2018, "2018"), (2019, "2019"), (2020, "2020"), (2021, "2021"), (2022, "2022"), (2023, "2023 (Jan-Jun)")]
eras = pd.DataFrame([row(e.index.year == y, lbl) for y, lbl in yrs])
ETF = pd.Timestamp("2021-10-18", tz="UTC")
pre = row(e.index < ETF, "pre-ETF  (to 2021-10-17)")
post = row(e.index >= ETF, "post-ETF (2021-10-18 ->)")
print("\nexcess of the 21->23 window over the average window, by era (bp per 2h):")
print(pd.concat([eras, pd.DataFrame([pre, post])]).round(2).to_string(index=False))

# ---- decay slope: daily excess on time (years), Newey-West lag 5
tt = ((e.index - e.index[0]).days / 365.25).values
ols = sm.OLS(e.values, sm.add_constant(tt)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
slope, p_two = ols.params[1], ols.pvalues[1]
p_decay = p_two / 2 if slope < 0 else 1 - p_two / 2                       # one-sided: is the slope NEGATIVE?
print(f"\nslope of excess over time: {slope:+.2f} bp per year (HAC se {ols.bse[1]:.2f}); one-sided p(decay) = {p_decay:.3f}")

signs = (eras["excess_bp"] > 0).astype(int)
n_pos = int(signs.sum())
print("sign pattern across the 7 eras (1 = positive):", "".join(map(str, signs)), f"-> {n_pos} of 7 positive")

# ---- verdict vs pre-committed rule
ratio = post["excess_bp"] / pre["excess_bp"]
cA = (post["excess_bp"] > 0) and (ratio >= 0.5)
cB = p_decay > 0.10
cC = n_pos >= 5
print(f"\npost/pre ratio = {ratio:.2f} (post {post['excess_bp']:.2f} bp, t {post['t']:.2f}) | "
      f"(a) post>0 & >=50% of pre: {cA} | (b) slope p>0.10: {cB} | (c) >=5 of 7 eras positive: {cC}")
refuted = (post["excess_bp"] <= 0) or ((p_decay <= 0.10) and (ratio < 0.5)) or (n_pos <= 3)
verdict = "REFUTED" if refuted else ("SUPPORTED" if (cA and cB and cC) else "INCONCLUSIVE")
print(f"C3 -> {verdict}")

# ---- plot: excess by era with 95% range; pre/post ETF as the last two bars
lab = list(eras["era"]) + ["", pre["era"], post["era"]]
x = list(range(7)) + [7.6, 8.6, 9.6]
vals = list(eras["excess_bp"]) + [np.nan, pre["excess_bp"], post["excess_bp"]]
err = [1.96 * s for s in list(eras["se_bp"]) + [np.nan, pre["se_bp"], post["se_bp"]]]
cols = [PAL[0]] * 7 + [GRAY, PAL[1], PAL[3]]
fig, ax = plt.subplots(figsize=(9.8, 4.6))
ax.bar(x, vals, yerr=err, color=cols, width=0.7, capsize=3, ecolor="#52514e")
ax.axhline(0, color="#0b0b0b", lw=0.8)
ax.axhline(e.mean(), color=GRAY, lw=1, ls="--", label=f"TRAIN average {e.mean():.1f} bp")
ax.set_xticks([xi for xi, l in zip(x, lab) if l]); ax.set_xticklabels([l for l in lab if l], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("21-23 UTC excess vs average window (bp per 2h)")
ax.legend(frameon=False, loc="upper left")
txt = {"SUPPORTED": "holds through the ETF era", "REFUTED": "fails the decay gate", "INCONCLUSIVE": "is inconclusive"}[verdict]
ax.set_title(f"{n_pos}/7 eras positive; post-ETF is {ratio:.0%} of pre-ETF ({post['excess_bp']:.1f} vs {pre['excess_bp']:.1f} bp): effect {txt}")
cellplot(fig, 3, "decay_by_era_train")
