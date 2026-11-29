# === Cell 3 — Stage 3: Costs + liquidity ======================================================
# State from Cells 1-2 in the persistent kernel.
#
# SPREAD: MEASURED (decision 2). Real FTMO bid/ask via spread_source.from_bidask - the exact,
# point-in-time half-spread. #016's flat assumption was 2-7x too low, which is why this is not a
# constant. Charged per bar at the bar the trade happens (data-hygiene rule 3).
#
# COMMISSION: conservative GUESS (decision 1b), anchored on a MEASURED number rather than invented.
# The log has FTMO's real rate: $0.25/deal = $0.50 round trip on FX (10 real deals), and $0 on
# US500.cash. The crypto group is unverified, so FX - the group that charges - is the conservative
# anchor. It is what killed #016-v3, so it is not assumed away.
#
# ENGINE GAP (PROTOCOL 7): FTMO bills a FLAT FEE PER DEAL. The engine's Commission has bps and
# per_share modes but no per-deal mode. A flat fee is therefore expressed as bps AT AN ASSUMED
# NOTIONAL, exact only at that size. The sensitivity below is not decoration - because the fee is
# flat, the bp cost is inversely proportional to trade size, and that decides viability.
#
# NOT MODELLED: MarketImpact and LiquidityCap both require volume for ADV; FTMO's feed carries none.
# Impact is UNMODELLED, not zero.
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from backtest.costs import RealizedSpread, Commission, CompositeCostModel
from backtest.costs import spread_source as ss

CAP = 100_000.0                      # book size; the unlevered position notional
FEE_PER_DEAL = 0.25                  # USD, measured on FTMO FX (alpha_log 2026-08-13)

bid = pd.DataFrame({SYM: j["bid"].values}, index=j.index)
ask = pd.DataFrame({SYM: j["ask"].values}, index=j.index)
half_bp = ss.from_bidask(bid, ask)

comm_bps_per_side = FEE_PER_DEAL / CAP * 1e4
costs = CompositeCostModel([RealizedSpread(half_bps=half_bp),
                            Commission(bps=comm_bps_per_side)])

print("COST MODEL")
print(f"  components: {[type(m).__name__ for m in costs.models]}")
print(f"  panel has volume: {panel.has_field('volume')}  -> no MarketImpact / LiquidityCap "
      f"(both need ADV). IMPACT IS UNMODELLED, NOT ZERO.")
print()
print("SPREAD - measured, and read AT THE BARS WE TRADE (not pooled)")
traded = ws.index[ws.diff().fillna(ws) != 0]
hb_all, hb_tr = half_bp[SYM], half_bp[SYM].reindex(traded).dropna()
print(f"  {'':<22}{'median':>9}{'mean':>9}{'p75':>9}{'p95':>9}{'n':>9}")
print(f"  {'all bars':<22}{hb_all.median():>9.4f}{hb_all.mean():>9.4f}"
      f"{hb_all.quantile(.75):>9.4f}{hb_all.quantile(.95):>9.4f}{len(hb_all):>9,}")
print(f"  {'bars we trade on':<22}{hb_tr.median():>9.4f}{hb_tr.mean():>9.4f}"
      f"{hb_tr.quantile(.75):>9.4f}{hb_tr.quantile(.95):>9.4f}{len(hb_tr):>9,}")
print(f"  ratio traded/all (median): {hb_tr.median()/hb_all.median():.3f}   "
      f"(>1 means we trade when it is EXPENSIVE)")
rt_tr = hb_tr.mean() * 2
print(f"  => mean round-trip spread on traded bars: {rt_tr:.4f} bp")

print()
print(f"COMMISSION - flat ${FEE_PER_DEAL}/deal expressed in bp, BY TRADE NOTIONAL")
print(f"  {'notional':>12}{'BTC @68k':>11}{'rt bp':>9}{'edge 1.07 net':>15}{'survives?':>11}")
EDGE = 1.07
for notion in (1_000, 5_000, 10_000, 50_000, 100_000, 500_000):
    rt = FEE_PER_DEAL * 2 / notion * 1e4
    net = EDGE - rt - rt_tr
    print(f"  {notion:>12,}{notion/68_340:>11.3f}{rt:>9.4f}{net:>15.3f}"
          f"{('yes' if net > 0 else 'NO'):>11}")
print(f"  book size used in the model: ${CAP:,.0f} -> {comm_bps_per_side*2:.4f} bp round trip")
print(f"  BREAK-EVEN commission (spread already paid): "
      f"${(EDGE - rt_tr) / 1e4 * CAP / 2:.2f} per deal at ${CAP:,.0f} notional")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
bins = np.linspace(0, max(hb_all.quantile(.995), hb_tr.quantile(.995)), 60)
ax[0].hist(hb_all, bins=bins, color=GRAY, alpha=.75, density=True, label="all bars")
ax[0].hist(hb_tr, bins=bins, color=PAL[0], alpha=.65, density=True, label="bars we trade on")
ax[0].legend(fontsize=8, frameon=False); ax[0].set_xlabel("half-spread (bp)")
ax[0].set_ylabel("density")
ax[0].set_title(f"Measured spread: we trade at {hb_tr.median()/hb_all.median():.2f}x the "
                f"typical half-spread", fontsize=10.5, loc="left")
nt = np.array([1_000, 5_000, 10_000, 50_000, 100_000, 500_000], float)
netv = EDGE - (FEE_PER_DEAL * 2 / nt * 1e4) - rt_tr
ax[1].semilogx(nt, netv, "o-", color=PAL[0], lw=2, ms=6)
ax[1].axhline(0, color=PAL[7], ls="--", lw=1.8)
ax[1].set_xlabel("trade notional (USD)"); ax[1].set_ylabel("net edge (bp)")
ax[1].set_title("A FLAT fee means viability depends on trade SIZE, not just the edge",
                fontsize=10.5, loc="left")
fig.suptitle("Cell 3 — costs configured: measured spread + conservative FX-anchored commission",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 3, "costs")
