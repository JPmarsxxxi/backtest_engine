# === Cell 6 — CPCV / multi-path (Stage 6, skills/06-splitters.md + 07-multipath.md) ===
# Run on the CLEAN window only (2020-09..2024-07). The recent period is already known net-negative
# (Cell 5); CPCV's job is to say how much of that window's Sharpe 1.01 was the particular path.
# purge_bars = 288 (one 24h day of 5-min bars) - comfortably longer than the 144-bar max hold.
from backtest.splitters import CombinatorialPurgedCV
from backtest.engine import MultiPathEngine

splitter = CombinatorialPurgedCV(n_splits=6, n_test_groups=2, purge_bars=288, embargo_pct=0.01)
print(f"CPCV: n_splits=6, n_test_groups=2, purge_bars=288 (1 day), embargo 1%")

t0 = time.time()
mp = MultiPathEngine(panel, strat["full"], splitter, costs=costs["A_ftmo"],
                     liquidity=liquidity, initial_capital=CAP).run(n_jobs=-1)
print(f"ran {mp.n_paths} paths from {mp.n_splits} splits in {time.time()-t0:.0f}s")

pr = mp.path_returns                                   # DataFrame: bars x paths
BPY = 288 * 365                                        # 5-min bars per year, 24/7 asset
sh = pr.mean() / pr.std() * np.sqrt(BPY)
sh = sh.replace([np.inf, -np.inf], np.nan).dropna()
print("\n" + "=" * 84)
print("CPCV Sharpe distribution — engine-net (spread + commission + impact), BEFORE swap")
print("=" * 84)
print(f"  paths            {len(sh)}")
print(f"  mean             {sh.mean():+.3f}")
print(f"  median           {sh.median():+.3f}")
print(f"  std              {sh.std():.3f}")
print(f"  min / max        {sh.min():+.3f} / {sh.max():+.3f}")
print(f"  share > 0        {(sh > 0).mean():.0%}")
print(f"  5th pct          {sh.quantile(.05):+.3f}")
print(f"  single-path ref  +1.01  (Cell 4, incl. swap)")

# swap is a per-trade event, not a per-bar rate (Cell 3 option c) - approximate its Sharpe drag
swap_drag = swaps["full"].mean() / np.array([t for t in [1]])[0]
gross_bp = np.array([(np.log(prices.BTCUSD.loc[t1]) - np.log(prices.BTCUSD.loc[t0])) * 1e4
                     for t0, t1, *_ in trades["full"]])
net_bp = gross_bp - 2 * COMM_BPS_SIDE - 2 * half_A.BTCUSD.reindex([t[0] for t in trades["full"]]).values
print(f"\n  swap costs {swaps['full'].mean():.2f} bp/trade = "
      f"{swaps['full'].mean()/net_bp.mean():.0%} of the pre-swap net -> shifts every path down by ~"
      f"{(swaps['full'].mean()/net_bp.std())*np.sqrt(len(trades['full'])/3.91):.2f} Sharpe")

dd = (mp.path_equity / mp.path_equity.cummax() - 1).min()
print(f"\n  max drawdown across paths: median {dd.median()*100:.1f}%  worst {dd.min()*100:.1f}%")
print(f"  paths breaching FTMO's 10% total-loss limit: {(dd < -0.10).sum()} of {len(dd)}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].hist(sh, bins=12, color=PAL[0], alpha=.85)
ax[0].axvline(sh.mean(), color=PAL[7], ls="--", lw=1.5, label=f"mean {sh.mean():.2f}")
ax[0].axvline(1.01, color=GRAY, ls=":", lw=1.5, label="single path 1.01")
ax[0].axvline(0, color="k", lw=.8)
ax[0].set_xlabel("Sharpe"); ax[0].set_title(f"CPCV Sharpe across {len(sh)} purged paths")
ax[0].legend(fontsize=8)
for c in mp.path_equity.columns:
    ax[1].plot(mp.path_equity.index, (mp.path_equity[c] / CAP - 1) * 100, color=PAL[0], lw=.7, alpha=.45)
ax[1].axhline(0, color=GRAY, lw=.8)
ax[1].set_ylabel("engine-net, %"); ax[1].set_title("the 15 purged equity paths")
ax[2].hist(dd * 100, bins=12, color=PAL[7], alpha=.85)
ax[2].axvline(-10, color="k", ls="--", lw=1.5, label="FTMO 10% limit")
ax[2].set_xlabel("max drawdown, %"); ax[2].set_title("drawdown across paths"); ax[2].legend(fontsize=8)
cellplot(fig, 6, "cpcv")
