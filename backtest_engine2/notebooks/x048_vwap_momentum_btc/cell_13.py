# =================================================================================================
# x048 CELL 13 — FIX TRIPWIRE (reuse `result`, no engine re-run) + ISOLATE THE 1-BAR LAG'S COST
#
# Cell 12's gross PnL/trade (~4.3bp) was ~11x smaller than Cell 8's causal EDA estimate (~49bp).
# Leading hypothesis: FieldSpec(lag=1) delays the strategy's entry by one 5m bar relative to Cell
# 8/10's timing (which entered exactly at the bar the extreme condition fired) -- and if this
# reversal decays fast right after the extreme (plausible; cf #027's 75%/bar decay), one bar could
# eat most of the edge. Test directly: same 427 episodes, same 48-bar hold, entry-at-t vs entry-at-t+1.

import numpy as np
import pandas as pd

# --- fix: gross mid-to-mid tripwire, reusing the already-computed `result` -------------------------
true_prices = prices[ASSET]  # local DataFrame from Cell 9, not panel.prices (that attr doesn't exist)
pos = result.positions[ASSET]
is_on = pos.abs() > 1e-9
entries_mask = is_on & ~is_on.shift(1).fillna(False)
exits_mask = (~is_on) & is_on.shift(1).fillna(False)
entry_times = pos.index[entries_mask]
exit_times = pos.index[exits_mask]
n_pairs = min(len(entry_times), len(exit_times))
print(f"Entries realized: {len(entry_times):,}   Exits realized: {len(exit_times):,}   Paired: {n_pairs:,}")

mid_entry = true_prices.reindex(entry_times[:n_pairs]).values
mid_exit = true_prices.reindex(exit_times[:n_pairs]).values
side = np.ones(n_pairs)
r = side * (mid_exit / mid_entry - 1) * 1e4
r = r[~np.isnan(r)]
m, t = r.mean(), r.mean() / r.std() * np.sqrt(len(r))
print(f"GROSS mid-to-mid (zero-cost), engine's actual entries/exits: {m:+.3f} bp/trade (t {t:+.1f}, n {len(r):,})")
print("(confirms Cell 12's gross_pnl/trade independently, from true prices, no engine bookkeeping)")

# --- isolate the lag: same episode set, entry-at-t vs entry-at-t+1 ---------------------------------
dist_arr = feat_dist[ASSET].values
thresh_arr = feat_thresh[ASSET].values
close_arr = close.values
n = len(dist_arr)
HOLD = 48

entry_idx = []
in_pos, bars_since = False, 0
for i in range(n):
    if in_pos:
        bars_since += 1
        if bars_since >= HOLD:
            in_pos = False
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            entry_idx.append(i)

entry_idx = np.array(entry_idx)
entry_idx = entry_idx[entry_idx + HOLD + 1 < n]  # keep room for the +1-lag exit too

gross_t0 = (close_arr[entry_idx + HOLD] / close_arr[entry_idx] - 1) * 1e4          # enter AT the signal bar
gross_t1 = (close_arr[entry_idx + 1 + HOLD] / close_arr[entry_idx + 1] - 1) * 1e4  # enter ONE BAR LATER

print(f"\nSame {len(entry_idx):,} episodes, same {HOLD}-bar hold:")
print(f"  enter AT signal bar (t)   : {gross_t0.mean():+.3f} bp/trade  (Cell 8/10 timing)")
print(f"  enter ONE BAR LATER (t+1) : {gross_t1.mean():+.3f} bp/trade  (real strategy's timing, FieldSpec(lag=1))")
print(f"  edge lost to the 1-bar lag: {gross_t0.mean() - gross_t1.mean():+.3f} bp/trade "
      f"({100*(1 - gross_t1.mean()/gross_t0.mean()):.1f}% of the t0 edge)")

# the single bar's own return, at the moment of the extreme -- how much reversion already happened
one_bar_ret = (close_arr[entry_idx + 1] / close_arr[entry_idx] - 1) * 1e4
print(f"\nReturn captured in JUST that first bar (t -> t+1), the one the lag misses: "
      f"{one_bar_ret.mean():+.3f} bp average (this IS the long-only reversal direction, so a positive "
      f"number here is edge realized before the lagged strategy ever gets to trade it)")

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(["enter at t\n(EDA timing)", "enter at t+1\n(real lag)"], [gross_t0.mean(), gross_t1.mean()],
       color=[PAL[0], PAL[3]])
ax.set_ylabel("gross bp/trade")
ax.set_title(f"x048 — the 1-bar decision lag's cost, same {len(entry_idx):,} episodes, {HOLD}-bar hold")
fig.tight_layout()
cellplot(fig, 13, "lag_isolation")
