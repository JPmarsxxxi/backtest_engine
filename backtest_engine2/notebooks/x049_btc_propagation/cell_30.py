# =================================================================================================
# x049 CELL 30 — DISCOVERY random-timing null RE-RUN with the indexing bug fixed (DISCOVERY data only).
# cell_23 drew entries on an ABSOLUTE bar index but RandomTimingStrategy matches them against a
# per-run RELATIVE counter (starts at 0 at engine start = bar WARMUP_BARS). Effects: entries >= n_bars-warmup
# never fired (fewer trades) and the first `warmup` bars (Feb-Mar 2020, the COVID crash) were never traded.
# Fix: draw on the relative index [0, n_run). Same engine, same costs, same 100 reps, same seeds.
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from backtest.engine import Engine

N_RUN = len(panel.dates) - WARMUP_BARS

def _null_fixed(seed, asset_list, cost_model):
    entries = random_entry_bars(N_ENTRIES_REAL, N_RUN, HOLD, 0, seed)
    rs = RandomTimingStrategy(entries, HOLD, asset_list)
    r = Engine(panel, rs, costs=cost_model, liquidity=None, initial_capital=1_000_000.0).run(start=panel.dates[WARMUP_BARS])
    rr = r.returns.dropna().to_numpy()
    p = (r.positions[asset_list].abs() > 1e-9).any(axis=1)
    return (rr.mean() / rr.std() * np.sqrt(ANN_FACTOR_H) if rr.std() > 0 else 0.0), int((p & ~p.shift(1).fillna(False)).sum())

out_a = Parallel(n_jobs=4)(delayed(_null_fixed)(2000 + i, [ASSET_ADA], costs_ada) for i in range(100))
out_b = Parallel(n_jobs=4)(delayed(_null_fixed)(1000 + i, BASKET, costs) for i in range(100))
for label, out, real in [("ADA-ONLY", out_a, rep_ada.sharpe), ("BASKET", out_b, rep_basket.sharpe)]:
    sh = np.array([o[0] for o in out]); nt = np.array([o[1] for o in out])
    print(f"{label}: FIXED null trades/rep mean {nt.mean():.1f} (target {N_ENTRIES_REAL})  Sharpe mean {sh.mean():+.3f} "
          f"sd {sh.std():.3f}  real {real:+.3f}  p(null>=real)={(sh >= real).mean():.2f}  "
          f"(old buggy null: p=" + ("0.91" if label == "ADA-ONLY" else "0.96") + ")")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, (label, out, real, c) in zip(ax, [("ADA-only", out_a, rep_ada.sharpe, PAL[1]), ("Basket", out_b, rep_basket.sharpe, PAL[0])]):
    a.hist([o[0] for o in out], bins=20, color=c, alpha=0.7)
    a.axvline(real, color="black", lw=2, label=f"real {real:.2f}")
    a.legend(fontsize=9); a.set_title(f"{label} — FIXED random-timing null (discovery)")
fig.tight_layout()
cellplot(fig, 30, "fixed_null_discovery")
