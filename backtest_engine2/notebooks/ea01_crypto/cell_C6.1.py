"""
Cell C6.1 — existence: BTC funding (expanding z, causal) -> ETH forward 12h return
cross-correlation, with BTC's own-coin equivalent (8h/24h/48h) alongside for context.

Rule pre-registered in cell_C6.1_rule.md. Read that file for the decision thresholds.
"""
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2\eda_auto")
import guard as G

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto"
CELL = "C6.1"

EXPLORE_END = pd.Timestamp("2023-01-01", tz="UTC")  # SUBCLAIMS.md explore/confirm boundary

# ---------------------------------------------------------------------------
# 1. BTC funding raw series -> causal expanding z (min_periods=10 prints ~3.3 days)
# ---------------------------------------------------------------------------
btc_fund = G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])
btc_fund = btc_fund.sort_index()

exp_mean = btc_fund["funding"].expanding(min_periods=10).mean()
exp_std = btc_fund["funding"].expanding(min_periods=10).std()
btc_fund_z = (btc_fund["funding"] - exp_mean) / exp_std
btc_fund_z = btc_fund_z.replace([np.inf, -np.inf], np.nan).dropna()
btc_fund_z.name = "btc_funding_z"

print(f"BTC funding prints usable for expanding z: {len(btc_fund_z)} "
      f"({btc_fund_z.index.min()} .. {btc_fund_z.index.max()})")

# ---------------------------------------------------------------------------
# 2. Headline: BTC funding z -> ETH forward 12h return (144 bars @ 5min), explore only
# ---------------------------------------------------------------------------
eth = G.panel("ethusdt", RUN, CELL, cols=["c"], with_funding=False)
eth_fwd12h = G.forward_return(eth, "bar_close", "bar_close", 144, RUN, CELL, entry_lag=1)

# causal cross-coin alignment: ETH sees the most recently PUBLISHED btc funding z, never future
btc_z_on_eth = btc_fund_z.reindex(eth.index, method="ffill")

eth_expl_mask = eth.index < EXPLORE_END
eth_df = pd.DataFrame({"btc_funding_z": btc_z_on_eth, "fwd12h": eth_fwd12h}).loc[eth_expl_mask]
eth_df = eth_df.dropna()

# non-overlapping sample: one obs per 144-bar horizon block, matching alpha_log.md's own convention
HORIZON_ETH = 144
eth_nonoverlap = eth_df.iloc[::HORIZON_ETH]

ic_eth, p_eth = spearmanr(eth_nonoverlap["btc_funding_z"], eth_nonoverlap["fwd12h"])
n_eth = len(eth_nonoverlap)
t_eth = ic_eth * np.sqrt(max(n_eth - 2, 0)) / np.sqrt(max(1 - ic_eth**2, 1e-12)) if n_eth > 2 else np.nan

print(f"\n=== HEADLINE: BTC funding z -> ETH fwd 12h return, explore, non-overlapping ===")
print(f"n={n_eth}  Spearman IC={ic_eth:.4f}  p={p_eth:.4g}  t={t_eth:.2f}")

# also report the overlapping (every-bar) IC for transparency, not as the decision number
ic_eth_all, p_eth_all = spearmanr(eth_df["btc_funding_z"], eth_df["fwd12h"])
print(f"(context, NOT the decision number) overlapping every-bar IC: n={len(eth_df)}  "
      f"IC={ic_eth_all:.4f}  p={p_eth_all:.4g}")

# ---------------------------------------------------------------------------
# 3. Context: BTC own-coin equivalent (mirrors C3.1's design), 8h/24h/48h = 96/288/576 bars
#    Computed here because C3.1 has not produced a report yet (RUN_STATE.json: "running").
# ---------------------------------------------------------------------------
btc = G.panel("btcusdt", RUN, CELL, cols=["c"], with_funding=False)
btc_z_on_btc = btc_fund_z.reindex(btc.index, method="ffill")

btc_expl_mask_full = btc.index < EXPLORE_END           # full BTC explore window (2020-09-01..)
btc_expl_mask_ethwin = (btc.index < EXPLORE_END) & (btc.index >= pd.Timestamp("2021-12-01", tz="UTC"))

context_rows = []
for label, hz_bars, hz_hours in [("8h", 96, 8), ("24h", 288, 24), ("48h", 576, 48)]:
    fwd = G.forward_return(btc, "bar_close", "bar_close", hz_bars, RUN, CELL, entry_lag=1)
    df_full = pd.DataFrame({"z": btc_z_on_btc, "fwd": fwd}).loc[btc_expl_mask_full].dropna()
    df_win = pd.DataFrame({"z": btc_z_on_btc, "fwd": fwd}).loc[btc_expl_mask_ethwin].dropna()

    for wname, dfx in [("full_btc_explore", df_full), ("eth_matched_window", df_win)]:
        nonoverlap = dfx.iloc[::hz_bars]
        if len(nonoverlap) > 2:
            ic, p = spearmanr(nonoverlap["z"], nonoverlap["fwd"])
            n = len(nonoverlap)
            t = ic * np.sqrt(n - 2) / np.sqrt(max(1 - ic**2, 1e-12))
        else:
            ic, p, n, t = np.nan, np.nan, len(nonoverlap), np.nan
        context_rows.append({"horizon": label, "window": wname, "n": n, "IC": ic, "p": p, "t": t})

ctx = pd.DataFrame(context_rows)
print("\n=== CONTEXT (mirrors C3.1's design, BTC funding z -> BTC own fwd return) ===")
print(ctx.to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Verdict against the pre-registered rule
# ---------------------------------------------------------------------------
if n_eth < 30:
    verdict = "INCONCLUSIVE (n<30)"
elif abs(ic_eth) >= 0.03:
    verdict = "SUPPORTED"
else:
    verdict = "REFUTED"

print(f"\n=== VERDICT: {verdict} ===  |IC|={abs(ic_eth):.4f} vs threshold 0.03, n={n_eth}")

# flag if cross-coin exceeds same-coin at comparable horizon (surprising, per the rule)
btc_24h_full = ctx[(ctx.horizon == "24h") & (ctx.window == "full_btc_explore")]["IC"].iloc[0]
flag = abs(ic_eth) > abs(btc_24h_full)
print(f"Flag - cross-coin IC ({ic_eth:.4f}) exceeds BTC-own 24h context IC ({btc_24h_full:.4f})? {flag}")

# ---------------------------------------------------------------------------
# 5. Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
q = pd.qcut(eth_nonoverlap["btc_funding_z"], 5, duplicates="drop")
grp = eth_nonoverlap.groupby(q, observed=True)["fwd12h"].mean() * 1e4
grp.plot(kind="bar", ax=ax, color="steelblue")
ax.set_ylabel("mean fwd 12h ETH return (bp)")
ax.set_xlabel("BTC funding z quintile (explore, non-overlapping)")
ax.tick_params(axis="x", rotation=30)

ax2 = axes[1]
labels = [f"{r.horizon}\n{r.window}" for r in ctx.itertuples()]
ax2.bar(range(len(ctx)), ctx["IC"], color=["darkorange" if "eth_matched" in w else "gray"
                                           for w in ctx["window"]])
ax2.axhline(0.03, color="green", linestyle="--", linewidth=1)
ax2.axhline(-0.03, color="green", linestyle="--", linewidth=1)
ax2.set_xticks(range(len(ctx)))
ax2.set_xticklabels(labels, fontsize=7)
ax2.set_ylabel("Spearman IC, BTC funding z -> BTC own fwd return")
ax2.set_title("context only, not the headline")

fig.suptitle(f"C6.1: BTC-funding-z -> ETH-fwd-12h IC = {ic_eth:.4f} (n={n_eth}) -> {verdict}")
fig.tight_layout()
out_path = RUN + r"\plots\cell_C6.1_btc_funding_leads_eth.png"
fig.savefig(out_path, dpi=110)
print(f"\nSaved plot to {out_path}")
