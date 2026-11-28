# === Cell 4 — Single-path engine run (Stage 4, skills/05-engine-single-path.md) ===
# Scenario B replaced: abdi_ranaldo collapsed to 0.0000 bp on 5-min bars, so the upper bound is the
# Roll effective spread measured in Cell 1 (4.47 bp round trip = 2.235 bp half), applied flat.
import time
from backtest.engine.engine import Engine

costs["B_upper"] = CompositeCostModel([Spread(half_bps=2.235),
                                       Commission(bps=COMM_BPS_SIDE),
                                       MarketImpact(k=0.1, kind="sqrt")])
print("scenario B replaced with the measured Roll bound: 2.235 bp half / 4.47 bp round trip\n")

CAP = 1_000_000.0
res, timing = {}, {}
for scen in ["A_ftmo", "B_upper"]:
    for k in ["full", "filter", "trunc", "trunc6"]:
        t0 = time.time()
        r = Engine(panel, strat[k], costs=costs[scen], liquidity=liquidity,
                   initial_capital=CAP).run()
        timing[(scen, k)] = time.time() - t0
        res[(scen, k)] = r
        print(f"  {scen:<8} {k:<7} {timing[(scen,k)]:>6.1f}s   equity end ${r.equity_curve.iloc[-1]:>12,.0f}"
              f"   bars {len(r.equity_curve):,}")

print(f"\ntotal engine time {sum(timing.values()):.0f}s for 8 runs on {len(panel.dates):,} bars")

# ---- results table: engine-net, then swap applied per trade (option c) --------------------------
print("\n" + "=" * 104)
print("RESULTS — engine is net of spread + commission + impact; swap added per trade afterwards")
print("=" * 104)
print(f"{'scen':<9}{'variant':<8}{'trades':>7}{'gross%':>9}{'engine net%':>12}{'swap bp':>9}"
      f"{'FINAL %':>9}{'net/yr':>8}{'Sharpe':>8}{'maxDD':>8}")
rows = []
for scen in ["A_ftmo", "B_upper"]:
    for k in ["full", "filter", "trunc", "trunc6"]:
        r = res[(scen, k)]
        eq = r.equity_curve
        ret = eq.pct_change().dropna()
        n = len(trades[k])
        swap_total_pct = swaps[k].sum() / 1e4 * 100          # bp -> % of notional, 1x per trade
        eng_pct = (eq.iloc[-1] / CAP - 1) * 100
        final_pct = eng_pct - swap_total_pct
        yrs = (panel.dates[-1] - panel.dates[0]).days / 365.25
        # per-trade series for Sharpe, net of everything
        sh = np.nan
        if n > 5:
            per = np.array([t[2] for t in trades[k]])        # bars held (unused, kept for clarity)
            gross_bp = np.array([(np.log(prices.BTCUSD.loc[t1]) - np.log(prices.BTCUSD.loc[t0])) * 1e4
                                 for t0, t1, *_ in trades[k]])
            net_bp = gross_bp - (2 * COMM_BPS_SIDE) - (2 * half_A.BTCUSD.reindex([t[0] for t in trades[k]]).values) - swaps[k]
            sh = (net_bp.mean() / net_bp.std()) * np.sqrt(n / yrs)
            g_pct = gross_bp.sum() / 1e4 * 100
        dd = (eq / eq.cummax() - 1).min() * 100
        rows.append(dict(scen=scen, k=k, n=n, gross=g_pct, eng=eng_pct, swap=swaps[k].mean(),
                         final=final_pct, per_yr=final_pct / yrs, sh=sh, dd=dd,
                         net_bp=net_bp))
        print(f"{scen:<9}{k:<8}{n:>7}{g_pct:>9.1f}{eng_pct:>12.1f}{swaps[k].mean():>9.2f}"
              f"{final_pct:>9.1f}{final_pct/yrs:>8.1f}{sh:>8.2f}{dd:>8.1f}")

R = pd.DataFrame(rows)
best = R[R.scen == "A_ftmo"].sort_values("sh", ascending=False).iloc[0]
print(f"\nbest under FTMO costs: {best.k}  ->  net Sharpe {best.sh:.2f}, {best.per_yr:.1f}%/yr, "
      f"maxDD {best.dd:.1f}%, {best.n} trades")

# ---- MANDATORY gross mid-to-mid tripwire (PROTOCOL section 6) -----------------------------------
gt = R[R.scen == "A_ftmo"].set_index("k")["gross"]
print(f"\nGROSS TRIPWIRE (zero costs): " + "  ".join(f"{k} {gt[k]:+.1f}%" for k in gt.index))
print("  non-zero gross => the edge is not quote mechanics." if gt.abs().min() > 1
      else "  WARNING: a gross row reads ~0 - edge may be quote mechanics. STOP.")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for k, c in zip(["full", "filter", "trunc", "trunc6"], [PAL[0], PAL[1], PAL[3], PAL[2]]):
    e = res[("A_ftmo", k)].equity_curve
    ax[0].plot(e.index, (e / CAP - 1) * 100, color=c, lw=1.2, label=k)
ax[0].axhline(0, color=GRAY, lw=.8)
ax[0].set_ylabel("engine-net return, %"); ax[0].set_title("equity, FTMO costs (before swap)")
ax[0].legend(fontsize=8)
ks = ["full", "filter", "trunc", "trunc6"]
ax[1].bar(ks, [R[(R.scen == "A_ftmo") & (R.k == k)].sh.iloc[0] for k in ks],
          color=[PAL[0], PAL[1], PAL[3], PAL[2]])
ax[1].axhline(1.15, ls="--", color=PAL[7], label="batch-member bar 1.15")
ax[1].set_ylabel("net Sharpe"); ax[1].set_title("net Sharpe after ALL costs incl. swap")
ax[1].legend(fontsize=8)
for i, k in enumerate(ks):
    v = R[(R.scen == "A_ftmo") & (R.k == k)]
    ax[1].text(i, v.sh.iloc[0] + .03, f"{v.n.iloc[0]} tr", ha="center", fontsize=8)
for k, c in zip(ks, [PAL[0], PAL[1], PAL[3], PAL[2]]):
    nb = R[(R.scen == "A_ftmo") & (R.k == k)].net_bp.iloc[0]
    ax[2].plot(np.cumsum(nb) / 100, color=c, lw=1.3, label=f"{k} {np.sum(nb)/100:+.0f}%")
ax[2].axhline(0, color=GRAY, lw=.8)
ax[2].set_xlabel("trade #"); ax[2].set_ylabel("cumulative net, %")
ax[2].set_title("per-trade net incl. swap"); ax[2].legend(fontsize=8)
cellplot(fig, 4, "engine_run")
