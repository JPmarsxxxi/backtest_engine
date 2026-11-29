import os, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import eda_guard as G
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

RUN = "notebooks/x105_eda_sonnet"
RETAIL = "count_long_short_ratio"
TOP = "sum_toptrader_long_short_ratio"

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2")

# --- metrics leg (spread inputs) ---
mdf = G.load(
    "data/btcusdt_metrics_5m.parquet", run_dir=RUN, cell="cell_04",
    declare=dict(instrument="BTCUSDT perpetual", venue="Binance USD-M futures", time_col="t",
                 columns={RETAIL: "ratio", TOP: "ratio"}),
    use=[RETAIL, TOP],
)

# --- price leg, loaded for the first time this run: `close` is a TRADE PRINT (last executed
# trade in the 5m Binance kline), not a mid, not a book side. BTCUSDT perpetual, Binance USD-M
# futures -- same instrument/venue as the metrics leg, different file. ---
pdf = G.load(
    "data/binance_btcusdtperp_5m.parquet", run_dir=RUN, cell="cell_04",
    declare=dict(instrument="BTCUSDT perpetual", venue="Binance USD-M futures", time_col="t",
                 columns={"close": "trade_print"}),
    use=["close"],
)

t_m = pd.to_datetime(mdf["t"])
explore_mask_m = (t_m >= "2020-09-01") & (t_m < "2022-01-01")
ex_m = mdf.loc[explore_mask_m].copy()
ex_m["t"] = pd.to_datetime(ex_m["t"])
ex_m = ex_m.sort_values("t").reset_index(drop=True)

t_p = pd.to_datetime(pdf["t"])
explore_mask_p = (t_p >= "2020-09-01") & (t_p < "2022-01-01")
ex_p = pdf.loc[explore_mask_p].copy()
ex_p["t"] = pd.to_datetime(ex_p["t"])
ex_p = ex_p.sort_values("t").reset_index(drop=True)

# --- spread construction, identical to cell_03: 7d rolling z-score, WIN=2016 bars ---
WIN = 2016
retail = pd.to_numeric(ex_m[RETAIL], errors="coerce")
top = pd.to_numeric(ex_m[TOP], errors="coerce")
z_retail = (retail - retail.rolling(WIN, min_periods=WIN).mean()) / retail.rolling(WIN, min_periods=WIN).std()
z_top = (top - top.rolling(WIN, min_periods=WIN).mean()) / top.rolling(WIN, min_periods=WIN).std()
spread = z_top - z_retail
spread_df = pd.DataFrame({"t": ex_m["t"], "spread": spread})

# --- trailing return / trailing vol from price, backward-looking only (no lookahead) ---
close = pd.to_numeric(ex_p["close"], errors="coerce")
log_close = np.log(close)
log_ret_1bar = log_close.diff()

def trailing_return(logp, w):
    return logp - logp.shift(w)

def trailing_vol(ret1, w):
    return ret1.rolling(w, min_periods=w).std()

windows = {"1d": 288, "7d": 2016, "28d": 8064}
price_feats = {"t": ex_p["t"]}
for name, w in windows.items():
    price_feats[f"tret_{name}"] = trailing_return(log_close, w)
    price_feats[f"tvol_{name}"] = trailing_vol(log_ret_1bar, w)
price_feats = pd.DataFrame(price_feats)

# --- exact-timestamp inner join, no fuzzy match, no forward-fill across sources ---
joined = pd.merge(spread_df, price_feats, on="t", how="inner")
n_metrics_explore = len(spread_df)
n_price_explore = len(price_feats)
n_joined = len(joined)

results = {}
for name in windows:
    sub = joined.dropna(subset=["spread", f"tret_{name}", f"tvol_{name}"])
    n = len(sub)
    r_ret, p_ret = pearsonr(sub["spread"], sub[f"tret_{name}"])
    r_vol, p_vol = pearsonr(sub["spread"], sub[f"tvol_{name}"])
    results[name] = dict(n=n, r_ret=r_ret, p_ret=p_ret, r_vol=r_vol, p_vol=p_vol)

print("=== C3.3 impostor: spread vs trailing return / trailing vol, EXPLORE ===")
print(f"metrics-leg EXPLORE rows: {n_metrics_explore} | price-leg EXPLORE rows: {n_price_explore} | "
      f"exact-t inner join: {n_joined}")
for name, w in windows.items():
    r = results[name]
    print(f"  window {name} ({w} bars, n={r['n']}): "
          f"corr(spread, trailing_return)={r['r_ret']:.4f} (p={r['p_ret']:.2e}) | "
          f"corr(spread, trailing_vol)={r['r_vol']:.4f} (p={r['p_vol']:.2e})")

# --- verdict, pre-committed in cell_04_rule.md, decided on PRIMARY window (7d) only ---
prim = results["7d"]
D = max(abs(prim["r_ret"]), abs(prim["r_vol"]))
if D >= 0.5:
    verdict = "REFUTED"
elif abs(prim["r_ret"]) <= 0.2 and abs(prim["r_vol"]) <= 0.2:
    verdict = "SUPPORTED"
else:
    verdict = "INCONCLUSIVE"

print(f"\nPrimary window (7d) decision variable D = max(|corr_ret|,|corr_vol|) = {D:.4f}")
print(f"VERDICT: {verdict}")

os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x105_eda_sonnet")
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

sub7 = joined.dropna(subset=["spread", "tret_7d", "tvol_7d"])
axes[0].scatter(sub7["tret_7d"], sub7["spread"], s=2, alpha=0.12, color=PAL[0])
axes[0].set_xlabel("trailing 7d return (log)", fontsize=8)
axes[0].set_ylabel("spread (z_top - z_retail)", fontsize=8)
axes[0].axhline(0, color=GRAY, lw=0.5)
axes[0].axvline(0, color=GRAY, lw=0.5)
axes[0].set_title(f"spread vs trailing return, r={prim['r_ret']:.3f}", fontsize=9)

labels, vals, colors = [], [], []
for name in windows:
    labels += [f"{name} ret", f"{name} vol"]
    vals += [results[name]["r_ret"], results[name]["r_vol"]]
    colors += [PAL[1], PAL[2]]
axes[1].bar(np.arange(len(vals)), vals, color=colors)
axes[1].set_xticks(np.arange(len(vals)))
axes[1].set_xticklabels(labels, fontsize=7, rotation=30)
axes[1].axhline(0.5, color="red", ls="--", lw=0.8, label="REFUTED >=|0.5|")
axes[1].axhline(-0.5, color="red", ls="--", lw=0.8)
axes[1].axhline(0.2, color=GRAY, ls=":", lw=0.8, label="SUPPORTED <=|0.2| (primary)")
axes[1].axhline(-0.2, color=GRAY, ls=":", lw=0.8)
axes[1].legend(fontsize=6)
axes[1].set_title("spread vs trailing return/vol, 3 windows (7d = primary)", fontsize=9)

fig.suptitle(f"C3.3 impostor: {verdict} -- primary-window D={D:.3f} vs pre-committed thresholds",
             fontsize=10, fontweight="bold")
fig.tight_layout()
cellplot(fig, 4, "impostor_trailing_vol_return")
