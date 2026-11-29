# Cell 2 - EDA C2: does the 21:00->23:00 UTC window beat an average 2h window, adjusting for best-of-24 selection?
# Decision rule (pre-committed): SUPPORTED if mean>0, rank<=3 of 24 start hours, selection-adjusted p<=0.10.
# REFUTED if mean<=0, or rank>8, or adjusted p>0.5. INCONCLUSIVE otherwise.
import sys; sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY, setup; setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
b30 = pd.read_parquet(f"{DATA}/btc_30m.parquet").drop_duplicates("open_time").sort_values("open_time").set_index("open_time")
px = b30["close"].copy(); px.index = px.index + pd.Timedelta("30min")     # price known at :00 / :30 (Cell 1 convention)
hourly = px[px.index.minute == 0]
grid = pd.date_range(hourly.index.min().ceil("D"), hourly.index.max(), freq="1h", tz="UTC")
lp = np.log(hourly.reindex(grid))                                          # NaN where a :00 price is missing (no ffill)

def start_matrix(hours):
    """rows = calendar day D (UTC), col s = log return (bp) from D+s h to D+(s+hours) h."""
    fwd = lp.shift(-hours) - lp                                            # return starting at each grid point
    df = fwd.to_frame("r"); df["d"] = df.index.floor("D"); df["h"] = df.index.hour
    return df.pivot(index="d", columns="h", values="r") * 1e4

W = start_matrix(2).dropna()                                               # 2h windows, all 24 starts present
H = start_matrix(1).reindex(W.index)                                       # 1h returns, same days
n_all = len(start_matrix(2)); print(f"days with all 24 two-hour windows: {len(W)} of {n_all} (dropped {n_all-len(W)} with a gap)")
print(f"sample: {W.index.min().date()} -> {W.index.max().date()}")

def stats(M):
    n = len(M); mu = M.mean(); sd = M.std(ddof=1); se = sd / np.sqrt(n)
    grand = mu.mean(); ex = mu - grand
    t = ex / se
    return pd.DataFrame({"mean_bp": mu, "excess_bp": ex, "se_bp": se, "excess_t": t,
                         "rank": mu.rank(ascending=False).astype(int)})

S = stats(W)
print(f"\naverage 2h window return (grand mean): {W.mean().mean():.2f} bp | n days = {len(W)}")
print("\n2h window return by START hour (UTC)  [rank 1 = highest mean]")
print(S.round(2).to_string())

# ---- selection-adjusted null: no time-of-day effect (every column demeaned), resample whole days
rng = np.random.default_rng(20260923)
Wd = (W - W.mean()).values
B = 5000; n = len(Wd); maxt = np.empty(B); tcol21 = np.empty(B)
for b in range(B):
    s = Wd[rng.integers(0, n, n)]
    mu = s.mean(0); se = s.std(0, ddof=1) / np.sqrt(n)
    t = (mu - mu.mean()) / se
    maxt[b] = t.max(); tcol21[b] = t[21]
obs_t21 = S.loc[21, "excess_t"]; obs_max = S["excess_t"].max()
p_adj21 = float((maxt >= obs_t21).mean())          # chance the BEST of 24 would look at least this good by luck
p_adj_best = float((maxt >= obs_max).mean())
p_raw21 = float((tcol21 >= obs_t21).mean())        # single-window (unadjusted) p
q90 = float(np.quantile(maxt, 0.90)); q95 = float(np.quantile(maxt, 0.95))
print(f"\nwindow 21->23: excess t = {obs_t21:.2f}, raw one-sided p = {p_raw21:.4f}, SELECTION-ADJUSTED p = {p_adj21:.4f}")
print(f"best window overall: start {int(S['excess_t'].idxmax())}h, t = {obs_max:.2f}, adjusted p = {p_adj_best:.4f}")
print(f"best-of-24 luck threshold on t: 90th pct = {q90:.2f}, 95th pct = {q95:.2f}")

# ---- the paper's literal single-hour claim: 'returns at 22:00 and 23:00' = hours starting 21 and 22
SH = stats(H.dropna())
print("\n1h return by START hour - paper's '22:00' and '23:00' returns are starts 21 and 22:")
print(SH.loc[[20, 21, 22, 23, 3, 4]].round(2).to_string())

# ---- information only: paper's own period vs after (proper era test is C3)
def sub(mask, name):
    Ms = W[mask]; St = stats(Ms)
    return dict(sample=name, n_days=len(Ms), mean_21_23_bp=round(St.loc[21, "mean_bp"], 2),
                excess_bp=round(St.loc[21, "excess_bp"], 2), excess_t=round(St.loc[21, "excess_t"], 2),
                rank_of_24=int(St.loc[21, "rank"]))
cut = pd.Timestamp("2023-06-30", tz="UTC")
info = pd.DataFrame([sub(W.index <= cut, "to 2023-06 (paper's period)"),
                     sub(W.index > cut, "2023-07 -> 2026-06 (unseen)"),
                     sub(np.ones(len(W), bool), "full")])
print("\nINFO ONLY (C3 does eras properly):"); print(info.to_string(index=False))

# ---- verdict vs pre-committed rule
mean21 = S.loc[21, "mean_bp"]; rk = int(S.loc[21, "rank"])
if mean21 <= 0 or rk > 8 or p_adj21 > 0.5: v = "REFUTED"
elif mean21 > 0 and rk <= 3 and p_adj21 <= 0.10: v = "SUPPORTED"
else: v = "INCONCLUSIVE"
print(f"\nmean = {mean21:.2f} bp | rank = {rk}/24 | adjusted p = {p_adj21:.4f}  ->  C2 {v}")

# ---- plot: excess mean by start hour, luck threshold as per-hour markers (bars above the tick beat best-of-24 luck at p=0.10)
fig, ax = plt.subplots(figsize=(9.8, 4.4))
cols = [PAL[0] if h == 21 else GRAY for h in S.index]
ax.bar(S.index, S["excess_bp"], color=cols, width=0.72)
ax.scatter(S.index, q90 * S["se_bp"], marker="_", s=260, color="#0b0b0b", zorder=3, label="best-of-24 luck (90th pct)")
ax.axhline(0, color="#0b0b0b", lw=0.8)
ax.set_xticks(range(24)); ax.set_xlabel("2-hour window START hour (UTC)   |   blue = 21:00-23:00 (the paper's window)")
ax.set_ylabel("mean 2h return minus average window (bp)")
ax.legend(frameon=False, loc="upper left")
verdict_txt = {"SUPPORTED": "stands out", "REFUTED": "does NOT stand out", "INCONCLUSIVE": "is borderline"}[v]
ax.set_title(f"21-23 UTC ranks {rk}/24 with {mean21:.1f} bp per 2h; adjusted for best-of-24 luck it {verdict_txt} (p={p_adj21:.2f})")
cellplot(fig, 2, "window_rank_vs_luck")
