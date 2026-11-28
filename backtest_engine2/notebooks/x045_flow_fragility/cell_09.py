# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# === Cell 9 — Monte Carlo null test (Stage 8, skills/10-simulation.md) — CHUNKED ===
# Weights are precomputed and keyed by timestamp, so on a synthetic price path the strategy places
# the SAME trades at the SAME times against prices unrelated to the funding signal. That is the null:
#   real Sharpe far in the right tail  => the trade TIMING carries information
#   real Sharpe mid-distribution       => the timing was arbitrary; the price path did the work
#
# 2026-09-01 FIX. The 2026-08-26 attempt died on MemoryError: 250 paths x 411,211 bars x 2 series
# is ~1.6 GB for joblib to pickle back from the workers, and the path TENSOR itself is another
# 822 MB (250 x 411,211 x 8 B) held in the parent. Run in chunks of 25, keep only the Sharpe and
# the max drawdown, drop the series. Chunk c draws seed 7+c; the generator seed stride is
# 10,000,007, so consecutive chunk seeds cannot collide -> 10 chunks of 25 are 250 INDEPENDENT
# paths, not 10 repeats of the same 25.
import time, gc, pickle
import numpy as np, pandas as pd
from backtest.simulation import (MonteCarloEngine, BlockBootstrapGenerator, PermutationGenerator)
from backtest.metrics import compute_metrics
from backtest.costs import CompositeCostModel, Commission, Spread

N_PATHS = 250
CHUNK   = 25
BPY     = 288 * 365

# ---- the real reference: account-level, pre-swap, clean window (the same call Cell 8 makes) ----
_r = res[("A_ftmo", "full")]
_rep = compute_metrics(_r.returns, _r.equity_curve, costs=_r.costs, trades=_r.trades, ann_factor=BPY)
real_sh = _rep.sharpe
real_dd = _rep.max_drawdown
print(f"real (account-level, pre-swap, clean 2020-09..2024-07): Sharpe {real_sh:+.3f}  maxDD {real_dd*100:.2f}%")

# ---- generator inputs + the MC cost model (from the Cell-9 probe) -------------------------------
bench_ret = prices.BTCUSD.pct_change().dropna()
mc_costs  = CompositeCostModel([Spread(half_bps=float(half_A.BTCUSD.median())),
                                Commission(bps=COMM_BPS_SIDE)])
print(f"MC cost model: flat Spread(half={float(half_A.BTCUSD.median()):.4f} bp) + Commission({COMM_BPS_SIDE}) "
      f"- MarketImpact dropped (synthetic panels carry no volume; impact measured ~0)")
rr = bench_ret.values.reshape(-1, 1)

GENS = {"block_bootstrap": lambda: BlockBootstrapGenerator(rr, block_length=288),
        "permutation":     lambda: PermutationGenerator(rr)}

n_chunks = N_PATHS // CHUNK
print(f"\nrunning {N_PATHS} paths x {len(GENS)} generators as {n_chunks} chunks of {CHUNK} "
      f"at ~8.8 s/path  (~{N_PATHS*len(GENS)*8.8/60:.0f} min total)\n", flush=True)

MC = {}
for gname, gfac in GENS.items():
    sh_parts, dd_parts = [], []
    t0 = time.time()
    for c in range(n_chunks):
        eng = MonteCarloEngine(strat["full"], {gname: gfac()}, assets=["BTCUSD"], dates=dates,
                               costs=mc_costs, initial_capital=CAP, warmup_bars=0)
        out = eng.run(n_paths=CHUNK, seed=7 + c, n_jobs=-1)
        pr  = out.path_returns[gname]  if isinstance(out.path_returns, dict) else out.path_returns
        eqp = out.path_equity[gname]   if isinstance(out.path_equity, dict)  else out.path_equity
        sh_parts.append((pr.mean() / pr.std() * np.sqrt(BPY)).replace([np.inf, -np.inf], np.nan).dropna())
        dd_parts.append((eqp / eqp.cummax() - 1).min())
        del out, pr, eqp, eng
        gc.collect()
        el = time.time() - t0
        print(f"  {gname:<17} chunk {c+1:>2}/{n_chunks}  {el/60:>5.1f} min elapsed  "
              f"({el/((c+1)*CHUNK):.1f} s/path)", flush=True)
    sh = pd.concat(sh_parts, ignore_index=True)     # chunks reuse path_0..path_24 -> ignore_index
    dd = pd.concat(dd_parts, ignore_index=True)
    MC[gname] = dict(sh=sh, dd=dd, secs=time.time() - t0)
    pct = (sh < real_sh).mean()
    print(f"\n{gname:<17} {len(sh):>4} paths in {MC[gname]['secs']/60:>5.1f} min | "
          f"null Sharpe mean {sh.mean():+.3f} sd {sh.std():.3f} | "
          f"p95 {sh.quantile(.95):+.3f} p99 {sh.quantile(.99):+.3f} max {sh.max():+.3f}")
    print(f"{'':<17} real {real_sh:+.3f} sits at the {pct*100:>5.1f}th percentile"
          f"  ->  p-value {1-pct:.4f}  {'SIGNIFICANT' if (1-pct) < 0.05 else 'NOT significant'}\n", flush=True)

with open("mc_stage8.pkl", "wb") as f:                       # survives kernel death
    pickle.dump({g: {"sh": MC[g]["sh"], "dd": MC[g]["dd"], "secs": MC[g]["secs"]} for g in MC}
                | {"real_sh": real_sh, "real_dd": real_dd, "n_paths": N_PATHS}, f)

print("=" * 92)
print("READ")
print("=" * 92)
for g in MC:
    s = MC[g]["sh"]
    print(f"  {g:<17} {(s >= real_sh).sum():>3} of {len(s)} null paths matched or beat the real Sharpe")
print(f"  drawdown: real {real_dd*100:.2f}%   null median {MC['block_bootstrap']['dd'].median()*100:.2f}%"
      f"   null worst {MC['block_bootstrap']['dd'].min()*100:.2f}%")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, g in enumerate(MC):
    a = ax[i]
    a.hist(MC[g]["sh"], bins=35, color=PAL[0] if i == 0 else PAL[3], alpha=.85)
    a.axvline(real_sh, color=PAL[7], lw=2, label=f"real {real_sh:.2f}")
    a.axvline(MC[g]["sh"].quantile(.95), color="k", ls="--", lw=1.2, label="null 95th pct")
    a.axvline(0, color=GRAY, lw=.8)
    p = 1 - (MC[g]["sh"] < real_sh).mean()
    a.set_title(f"{g}  (p = {p:.3f}, n={len(MC[g]['sh'])})"); a.set_xlabel("Sharpe"); a.legend(fontsize=8)
a = ax[2]
a.hist(MC["block_bootstrap"]["dd"] * 100, bins=30, color=PAL[1], alpha=.85, label="null")
a.axvline(real_dd * 100, color=PAL[7], lw=2, label=f"real {real_dd*100:.2f}%")
a.axvline(-10, color="k", ls="--", lw=1.4, label="FTMO limit")
a.set_xlabel("max drawdown, %"); a.set_title("drawdown vs the null"); a.legend(fontsize=8)
cellplot(fig, 9, "monte_carlo")
