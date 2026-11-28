# === Cell 3 — Stage 3: Costs ==================================================================
# Time-varying MEASURED half-spread at the two quotes this book actually crosses (PROTOCOL §6:
# never a flat median for a strategy that trades at specific clock times — the #016 lesson).
#   ENTRY  18:05 NY on the eve   (swap-free reopen; live overnight_live_v2.py:34 ENTER=(18,0))
#   EXIT   09:30 NY next morning (cash open)
# Sourced from Dukascopy USA500IDXUSD BID/ASK 1-min, banked by _x037_pull_spreads.py.
#
# NO SWAP and NO COMMISSION — both VERIFIED, not assumed, on 10 real FTMO US500.cash fills:
#   commission 0.00 on every deal; swap 0.00 on the one-night trades; swap -0.14 (= -1.81 bp) only
#   on a position that overstayed into a rollover, matching -1.75 bp computed from symbol_info.
# The 18:05 entry sits after the daily break, so the round trip never spans a rollover.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.costs import RealizedSpread, CompositeCostModel
from cellplot import cellplot, PAL, GRAY

FLAT_ASSUMPTION_RT = 0.80        # the number we would have used without measuring

sp = pd.read_parquet(r"C:\Users\User\backtest_engine\backtest_engine2\data\x037_spread_stamps.parquet")
sp["eve_date"] = pd.to_datetime(sp.eve_date)
sp["exit_date"] = pd.to_datetime(sp.exit_date)

# ---- map the two measured quotes onto their panel stamps --------------------------------------
entry_stamp = sp.eve_date + pd.Timedelta(hours=16)
exit_stamp = sp.exit_date + pd.Timedelta(hours=9, minutes=30)

half = pd.Series(np.nan, index=panel.dates)
half.loc[half.index.intersection(entry_stamp)] = sp.set_index(entry_stamp).entry_half_bp.reindex(
    half.index.intersection(entry_stamp)).values
half.loc[half.index.intersection(exit_stamp)] = sp.set_index(exit_stamp).exit_half_bp.reindex(
    half.index.intersection(exit_stamp)).values

# Untraded bars: fill with the median so the frame has no NaN. INERT — trades are 0 on those bars,
# and cost = |trades| * half/1e4, so the value there cannot affect any result.
traded_mask = half.notna()
half = half.fillna(half.median())
spread_frame = pd.DataFrame({"SPX_ON": half.values}, index=panel.dates)

costs = CompositeCostModel([RealizedSpread(half_bps=spread_frame)])

# ---- validation: every stamp the strategy TRADES must carry a real value -----------------------
w_nonzero = w[w > 0].index                                   # entry stamps, from Cell 2
need = w_nonzero.union(pd.DatetimeIndex(exit_stamp))
covered = spread_frame.loc[spread_frame.index.intersection(need), "SPX_ON"]
in_window = need[need >= pd.Timestamp("2013-01-01")]

print("Cost components:", [type(m).__name__ for m in costs.models])
print(f"Panel has volume: {panel.has_field('volume')}   -> no MarketImpact / LiquidityCap "
      f"(PROTOCOL §6 exception, as in #023)")
print(f"swap: 0 (18:05 entry clears the rollover)   commission: 0 (verified on 10 live fills)")
print()
print(f"events with measured stamps  {len(sp)}   traded bars covered {int(traded_mask.sum())}")
print(f"NaN in spread frame          {int(spread_frame.SPX_ON.isna().sum())}")
print(f"stamps needing a quote in the 2013+ cost window: {len(in_window)}   "
      f"all present: {bool(spread_frame.loc[in_window, 'SPX_ON'].notna().all())}")
print()
print(f"  measured half-spread   entry(18:05) {sp.entry_half_bp.median():.2f} bp   "
      f"exit(09:30) {sp.exit_half_bp.median():.2f} bp")
print(f"  ROUND TRIP median      {(sp.entry_half_bp + sp.exit_half_bp).median():.2f} bp   "
      f"vs flat assumption {FLAT_ASSUMPTION_RT:.2f} bp  "
      f"= {(sp.entry_half_bp + sp.exit_half_bp).median() / FLAT_ASSUMPTION_RT:.1f}x")
print(f"  reopen premium         entry / exit = {sp.entry_half_bp.median() / sp.exit_half_bp.median():.2f}x")
print(f"  measured (not backfilled): entry {sp.entry_measured.mean():.0%}, exit {sp.exit_measured.mean():.0%}")

rt = sp.entry_half_bp + sp.exit_half_bp
# Computed from the Cell 1 series, never hardcoded: a stale literal here quietly survived the
# zero-gap correction on 2026-08-15 and kept reporting a gross that no longer existed.
gross_win = on_bp[eve & keep & (d_now >= pd.Timestamp("2013-01-01"))].mean()
print(f"\n  edge/cost coverage: {gross_win:+.2f} bp gross (2013+) / {rt.median():.2f} bp median "
      f"= {gross_win / rt.median():.1f}x   |  vs mean cost {rt.mean():.2f} bp "
      f"= {gross_win / rt.mean():.1f}x   (standing rule: >= 5-10x or kill)")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))

m = sp.entry_measured & sp.exit_measured
ax[0].scatter(sp.eve_date[m], rt[m], s=26, color=PAL[0], label="both quotes measured")
ax[0].scatter(sp.eve_date[~m], rt[~m], s=26, facecolors="none", edgecolors=PAL[3],
              linewidths=1.4, label="entry backfilled (scaled)")
ax[0].axhline(FLAT_ASSUMPTION_RT, color=GRAY, ls="--", lw=1.3)
ax[0].text(sp.eve_date.min(), FLAT_ASSUMPTION_RT + 0.12, "flat assumption 0.80 bp",
           color=GRAY, fontsize=8)
ax[0].set_ylabel("round-trip cost (bp)")
ax[0].set_title("Real cost ran 2-4x the flat number until ~2021", fontsize=10.5)
ax[0].legend(fontsize=8, frameon=False)
ax[0].tick_params(axis="x", rotation=30, labelsize=8)

yr = sp.eve_date.dt.year
byyr = sp.groupby(yr)[["entry_half_bp", "exit_half_bp"]].median()
ax[1].plot(byyr.index, byyr.entry_half_bp, marker="o", ms=4, color=PAL[0], label="entry 18:05 (reopen)")
ax[1].plot(byyr.index, byyr.exit_half_bp, marker="o", ms=4, color=PAL[1], label="exit 09:30 (cash open)")
ax[1].set_ylabel("half-spread (bp)")
ax[1].set_title("The entry quote is systematically the wider one", fontsize=10.5)
ax[1].legend(fontsize=8, frameon=False)
ax[1].tick_params(axis="x", rotation=45, labelsize=8)

fig.suptitle(f"Measured round trip {rt.median():.2f} bp = "
             f"{rt.median() / FLAT_ASSUMPTION_RT:.1f}x the flat assumption; "
             f"reopen quote {sp.entry_half_bp.median() / sp.exit_half_bp.median():.2f}x the exit quote",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 3, "measured_spread")
