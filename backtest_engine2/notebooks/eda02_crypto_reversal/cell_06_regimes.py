# Cell 6 — Regimes (Step 5 diagnostic): is H7 specific to a market regime? Where do its underwater periods sit?
# Stage 6. Diagnostics · Depends on: Cells 1-5
# Decisions (user, 2026-10-04): H7, k = 0, LOW cost, both universes; regimes (c) = simple buckets as the MAIN view
# (bull/bear x calm/wild, 4 regimes) + k-means as a CROSS-CHECK only.
# Conditioning look-ahead rule (data-hygiene trap catalogue): every feature is measured at the START of the holding day
# (00:00 UTC stamp E, using closes up to and including E) and labels the return earned over (E, E + 1 day].
# Bucket cut-offs use PAST data only (expanding median, shifted). k-means is fitted on the whole TRAIN sample - a
# descriptive cross-check, NOT a trading rule.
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
from backtest.costs import Commission, CompositeCostModel, RealizedSpread  # noqa: E402
from backtest.data.panel import DataPanel  # noqa: E402
from backtest.engine.engine import Engine  # noqa: E402
from eda02_costs import FTMOSwapNightly  # noqa: E402
from eda02_strategies import CrashRebound, daily_panel, h7_weights_table  # noqa: E402

setup()
START, END = pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-03-19 23:00", tz="UTC")
prices = pd.read_parquet("prices_close_stamped.parquet")
volume = pd.read_parquet("volume_close_stamped.parquet")
lo = pd.read_parquet("half_spread_bp_hourly_LOW.parquet")
ALL = list(prices.columns)
UNI = {"all10": ALL, "measured7": [c for c in ALL if c not in ("BNBUSD", "SOLUSD", "BCHUSD")]}

# ---------------- features at each 00:00 stamp E (past + present only) ----------------
r = daily_panel(prices)["r"]                                        # day return labelled by its END stamp
btc = prices["BTCUSD"][prices.index.hour == 0].dropna()             # BTC close at each 00:00
lr = np.log(btc).diff()
F = pd.DataFrame(index=btc.index)
F["btc_vs_ma200"] = btc / btc.rolling(200, min_periods=200).mean() - 1
F["btc_vol30"] = lr.rolling(30, min_periods=25).std() * np.sqrt(365)
F["btc_dd_365h"] = btc / btc.rolling(365, min_periods=200).max() - 1      # distance from trailing-365d high
F["btc_ret30"] = btc / btc.shift(30) - 1
F["dispersion30"] = r.std(axis=1).rolling(30, min_periods=20).mean()
F = F.reindex(r.index)
bull = F["btc_vs_ma200"] > 0
vol_cut = F["btc_vol30"].expanding(90).median().shift(1)            # past-only cut-off
wild = F["btc_vol30"] > vol_cut
regime = pd.Series(np.where(F["btc_vs_ma200"].isna() | vol_cut.isna(), "n/a",
                            np.where(bull, "BULL", "BEAR") + np.char.add("-", np.where(wild, "wild", "calm"))),
                   index=F.index)

# ---------------- strategy daily returns, labelled by regime at the START of the day ----------------
def run(cols):
    panel = DataPanel(prices[cols], volume=volume[cols], check_outliers=False)
    cm = CompositeCostModel([RealizedSpread(half_bps=lo[cols]), Commission(bps=3.25), FTMOSwapNightly(prices.index)])
    res = Engine(panel, CrashRebound(k=0), costs=cm).run(start=START, end=END)
    eq = res.equity_curve[res.equity_curve.index.hour == 0]
    pos = res.positions[cols].abs().sum(axis=1)
    return eq, pos[pos.index.hour == 0]


def regime_table(eq, pos, label):
    d = eq.pct_change().dropna()                                     # return over (E-1d, E], labelled by END E
    start = d.index - pd.Timedelta("1D")                             # the day's START stamp
    reg = label.reindex(start).to_numpy()
    active = pos.reindex(start).fillna(0).to_numpy() > 0
    dd = eq / eq.cummax() - 1
    deepen = (dd.diff().reindex(d.index) < 0).to_numpy()            # days the drawdown got deeper
    df = pd.DataFrame({"ret": d.to_numpy(), "reg": reg, "active": active, "deepen": deepen,
                       "under": (dd.reindex(d.index) < 0).to_numpy()}, index=d.index)
    tot_loss = df.loc[df.deepen, "ret"].sum()
    g = df.groupby("reg")
    t = pd.DataFrame({
        "days": g.size(),
        "days_in_position": g.active.sum(),
        "mean_ret_active_bp": g.apply(lambda x: x.loc[x.active, "ret"].mean() * 1e4).round(1),
        "hit_active": g.apply(lambda x: (x.loc[x.active, "ret"] > 0).mean()).round(2),
        "IR_ann": g.ret.apply(lambda x: x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else np.nan).round(2),
        "share_of_total_pnl": (g.ret.sum() / df.ret.sum()).round(2),
        "share_of_drawdown_loss": g.apply(lambda x: x.loc[x.deepen, "ret"].sum() / tot_loss).round(2),
        "share_days_underwater": g.under.mean().round(2),
    })
    return t, df


pd.set_option("display.width", 250)
dfs = {}
for u, cols in UNI.items():
    eq, pos = run(cols)
    t, df = regime_table(eq, pos, regime)
    dfs[u] = (eq, df)
    print(f"\nREGIME BUCKETS - H7 k=0 LOW, {u} (regime measured at the START of each day; n/a = not enough history yet)\n{t.to_string()}")
    t.to_csv(f"cell_06_regimes_{u}.csv")

# per-POSITION gross by regime (all 10): each H7 entry (coin, day E) and the next day's return
W7 = h7_weights_table(r)
ent = W7.stack()
ent = ent[ent > 0]
g = pd.DataFrame({"E": ent.index.get_level_values(0), "coin": ent.index.get_level_values(1)})
g["gross_bp"] = [r.shift(-1).at[e, c] * 1e4 for e, c in zip(g.E, g.coin)]
g["reg"] = regime.reindex(g.E).to_numpy()
g = g[(g.E >= START) & (g.E <= END)].dropna(subset=["gross_bp"])
pg = g.groupby("reg").gross_bp.agg(positions="size", mean_gross_bp="mean",
                                   t=lambda x: x.mean() / x.std() * np.sqrt(len(x)), hit=lambda x: (x > 0).mean()).round(2)
print("\nPER-POSITION GROSS by regime (all 10, next-day return after each H7 trigger, zero cost)\n", pg.to_string())

# ---------------- underwater EPISODES (all10): where do they start and deepen? ----------------
eq = dfs["all10"][0]
dd = eq / eq.cummax() - 1
ep, cur = [], None
for t_, v in dd.items():
    if v < 0 and cur is None:
        cur = {"start": t_, "trough": t_, "depth": v}
    elif v < 0:
        if v < cur["depth"]:
            cur.update(trough=t_, depth=v)
    elif cur is not None:
        cur["end"] = t_; ep.append(cur); cur = None
if cur is not None:
    cur["end"] = None; ep.append(cur)
ep = pd.DataFrame(ep)
ep["days"] = ((ep["end"].fillna(eq.index[-1]) - ep["start"]) / pd.Timedelta("1D")).astype(int)
big = ep[ep.depth < -0.10].copy()
for col, f in (("btc_vs_ma200", "{:+.0%}"), ("btc_vol30", "{:.0%}"), ("btc_ret30", "{:+.0%}")):
    big[f"{col}_at_start"] = [f.format(F[col].get(s, np.nan)) for s in big.start]
big["regime_mix_start->trough"] = [regime.loc[s:tr].value_counts(normalize=True).round(2).to_dict() for s, tr in zip(big.start, big.trough)]
big["depth"] = (100 * big.depth).round(1)
print("\nUNDERWATER EPISODES deeper than -10% (all10):\n",
      big[["start", "trough", "end", "days", "depth", "btc_vs_ma200_at_start", "btc_vol30_at_start", "btc_ret30_at_start",
           "regime_mix_start->trough"]].to_string(index=False))

# ---------------- k-means cross-check (whole-sample fit, descriptive only) ----------------
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
feat = ["btc_vs_ma200", "btc_vol30", "btc_dd_365h", "btc_ret30", "dispersion30"]
X = F[feat].dropna()
X = X[(X.index >= START) & (X.index <= END)]
km = KMeans(n_clusters=4, n_init=20, random_state=49).fit(StandardScaler().fit_transform(X))
cl = pd.Series(km.labels_, index=X.index).map(lambda i: f"C{i}")
cent = X.groupby(cl.to_numpy()).mean()
t, _ = regime_table(*run(ALL), cl.reindex(F.index).fillna("n/a"))
print("\nK-MEANS CROSS-CHECK (4 clusters, whole-sample fit - descriptive only), all10\ncluster centres:\n",
      cent.round(3).to_string(), "\n", t.to_string())
print("\nhow k-means clusters map onto the buckets (share of days):\n",
      pd.crosstab(cl, regime.reindex(cl.index), normalize="index").round(2).to_string())

import matplotlib.pyplot as plt  # noqa: E402
cols = {"BULL-calm": PAL[0], "BULL-wild": PAL[2], "BEAR-calm": PAL[1], "BEAR-wild": PAL[5], "n/a": GRAY}
eq_all, df_all = dfs["all10"]
fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(eq_all.index, eq_all / eq_all.iloc[0], color="#222", lw=1.0)
reg_d = regime.reindex(eq_all.index - pd.Timedelta("1D"))
for i in range(1, len(eq_all)):
    axes[0].axvspan(eq_all.index[i - 1], eq_all.index[i], color=cols.get(reg_d.iloc[i], GRAY), alpha=0.18, lw=0)
axes[0].set_yscale("log")
axes[0].set_title("H7 k=0 LOW, all10 equity (log); background = regime at the start of each day", loc="left", fontsize=10)
for k_, c_ in cols.items():
    axes[0].plot([], [], color=c_, lw=6, alpha=0.4, label=k_)
axes[0].legend(frameon=False, fontsize=8, ncol=5)
ddp = eq_all / eq_all.cummax() - 1
axes[1].fill_between(ddp.index, 100 * ddp, 0, color=PAL[5], alpha=0.5)
axes[1].set_ylabel("drawdown %")
fig.suptitle("Cell 6 — H7 by market regime (bull/bear = BTC vs 200-day mean; wild/calm = BTC 30d vol vs its past median)",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 6, "regimes")
