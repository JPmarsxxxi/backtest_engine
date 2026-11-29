# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# === Cell 9b — the PERMUTATION null, which Cell 9 could not reach ===
# Cell 9's block_bootstrap leg completed (250 paths, p = 0.0120). The permutation leg died on an
# off-by-one: bench_ret = prices.pct_change().dropna() is 411,210 long, one SHORTER than dates
# (411,211), because the first bar has no return. BlockBootstrapGenerator resamples blocks with
# replacement so it does not care; PermutationGenerator permutes the ACTUAL history and refuses
# n_steps > T. Fix: keep the first bar as a 0.0 return instead of dropping it, so the series is
# exactly as long as the date index.
#   Footnote: the block_bootstrap leg above therefore ran on a pool one bar shorter. In a 411,210
#   point pool used only to draw blocks from, a single leading zero is immaterial - but it is a
#   difference, and it is recorded here rather than smoothed over.
import time, gc, pickle
import numpy as np, pandas as pd
from backtest.simulation import MonteCarloEngine, PermutationGenerator

assert "MC" in dir() and "block_bootstrap" in MC, "Cell 9's block_bootstrap result is GONE - rerun Cell 9"
print(f"carried over: block_bootstrap {len(MC['block_bootstrap']['sh'])} paths, "
      f"real_sh {real_sh:+.3f}")

CHUNK, N_PATHS, BPY = 25, 250, 288 * 365
bench_ret_full = prices.BTCUSD.pct_change().fillna(0.0)          # len == len(dates)
assert len(bench_ret_full) == len(dates), f"{len(bench_ret_full)} != {len(dates)}"
rr_full = bench_ret_full.values.reshape(-1, 1)
print(f"padded history T={len(rr_full)} vs n_steps={len(dates)}  -> permutation can sample\n", flush=True)

gname, n_chunks = "permutation", N_PATHS // CHUNK
sh_parts, dd_parts, t0 = [], [], time.time()
for c in range(n_chunks):
    eng = MonteCarloEngine(strat["full"], {gname: PermutationGenerator(rr_full)},
                           assets=["BTCUSD"], dates=dates, costs=mc_costs,
                           initial_capital=CAP, warmup_bars=0)
    out = eng.run(n_paths=CHUNK, seed=7 + c, n_jobs=-1)
    pr  = out.path_returns[gname]  if isinstance(out.path_returns, dict) else out.path_returns
    eqp = out.path_equity[gname]   if isinstance(out.path_equity, dict)  else out.path_equity
    sh_parts.append((pr.mean() / pr.std() * np.sqrt(BPY)).replace([np.inf, -np.inf], np.nan).dropna())
    dd_parts.append((eqp / eqp.cummax() - 1).min())
    del out, pr, eqp, eng; gc.collect()
    el = time.time() - t0
    print(f"  {gname:<17} chunk {c+1:>2}/{n_chunks}  {el/60:>5.1f} min elapsed", flush=True)

sh = pd.concat(sh_parts, ignore_index=True); dd = pd.concat(dd_parts, ignore_index=True)
MC[gname] = dict(sh=sh, dd=dd, secs=time.time() - t0)
pct = (sh < real_sh).mean()
print(f"\n{gname:<17} {len(sh):>4} paths in {MC[gname]['secs']/60:>5.1f} min | "
      f"null Sharpe mean {sh.mean():+.3f} sd {sh.std():.3f} | "
      f"p95 {sh.quantile(.95):+.3f} p99 {sh.quantile(.99):+.3f} max {sh.max():+.3f}")
print(f"{'':<17} real {real_sh:+.3f} sits at the {pct*100:>5.1f}th percentile"
      f"  ->  p-value {1-pct:.4f}  {'SIGNIFICANT' if (1-pct) < 0.05 else 'NOT significant'}\n")

with open("mc_stage8.pkl", "wb") as f:
    pickle.dump({g: {"sh": MC[g]["sh"], "dd": MC[g]["dd"], "secs": MC[g]["secs"]} for g in MC}
                | {"real_sh": real_sh, "real_dd": real_dd, "n_paths": N_PATHS}, f)

print("=" * 92); print("READ"); print("=" * 92)
for g in MC:
    s = MC[g]["sh"]
    print(f"  {g:<17} {(s >= real_sh).sum():>3} of {len(s)} null paths matched or beat real "
          f"{real_sh:+.3f}   (p = {1-(s < real_sh).mean():.4f})")
print(f"  drawdown: real {real_dd*100:.2f}%   null median {MC['block_bootstrap']['dd'].median()*100:.2f}%"
      f"   null worst {MC['block_bootstrap']['dd'].min()*100:.2f}%")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, g in enumerate(["block_bootstrap", "permutation"]):
    a = ax[i]
    a.hist(MC[g]["sh"], bins=35, color=PAL[0] if i == 0 else PAL[3], alpha=.85)
    a.axvline(real_sh, color=PAL[7], lw=2, label=f"real {real_sh:.2f}")
    a.axvline(MC[g]["sh"].quantile(.95), color="k", ls="--", lw=1.2, label="null 95th pct")
    a.axvline(0, color=GRAY, lw=.8)
    a.set_title(f"{g}  (p = {1-(MC[g]['sh'] < real_sh).mean():.3f}, n={len(MC[g]['sh'])})")
    a.set_xlabel("Sharpe"); a.legend(fontsize=8)
a = ax[2]
a.hist(MC["block_bootstrap"]["dd"] * 100, bins=30, color=PAL[1], alpha=.85, label="null")
a.axvline(real_dd * 100, color=PAL[7], lw=2, label=f"real {real_dd*100:.2f}%")
a.axvline(-10, color="k", ls="--", lw=1.4, label="FTMO limit")
a.set_xlabel("max drawdown, %"); a.set_title("drawdown vs the null"); a.legend(fontsize=8)
cellplot(fig, 9, "monte_carlo")
