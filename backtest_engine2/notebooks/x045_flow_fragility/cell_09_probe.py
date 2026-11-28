# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# === Cell 9 (probe) — Monte Carlo timing before committing (Stage 8, skills/10-simulation.md) ===
# The null: our weights are PRECOMPUTED and keyed by timestamp, so on a synthetic price path the
# strategy places the SAME trades at the SAME times against prices unrelated to the funding signal.
# Real Sharpe far in the right tail => the timing carries information. Mid-distribution => it did not.
from backtest.simulation import (MonteCarloEngine, BlockBootstrapGenerator, PermutationGenerator)

real_ret = res[("A_ftmo", "full")].returns
bench_ret = prices.BTCUSD.pct_change().dropna()          # the underlying, for the generators to mimic

mc_costs = CompositeCostModel([Spread(half_bps=float(half_A.BTCUSD.median())),
                               Commission(bps=COMM_BPS_SIDE)])
print(f"MC cost model: flat Spread(half={float(half_A.BTCUSD.median()):.4f} bp) + Commission({COMM_BPS_SIDE}) "
      f"- MarketImpact dropped (synthetic panels carry no volume; impact measured ~0)")

rr = bench_ret.values.reshape(-1, 1)                     # (T, n_assets) ndarray, not a DataFrame
gens = {"block_bootstrap": BlockBootstrapGenerator(rr, block_length=288)}   # 1-day mean block
try:
    eng = MonteCarloEngine(strat["full"], gens, assets=["BTCUSD"], dates=dates,
                           costs=mc_costs, initial_capital=CAP, warmup_bars=0)
    t0 = time.time()
    probe = eng.run(n_paths=8, seed=1, n_jobs=-1)
    el = time.time() - t0
    print(f"\n8 paths in {el:.1f}s  ->  {el/8:.2f}s/path")
    for n in (100, 250, 500, 1000):
        print(f"   {n:>5} paths -> {el/8*n/60:>6.1f} min")
    pr = probe.path_returns
    sh = (pr.mean() / pr.std() * np.sqrt(288 * 365)).replace([np.inf, -np.inf], np.nan).dropna()
    print(f"\nprobe Sharpes: {', '.join(f'{v:+.2f}' for v in sh)}")
    print(f"real (pre-swap, account-level): +1.263")
except Exception as e:
    print(f"\nMonteCarloEngine failed: {type(e).__name__}: {e}")
    import traceback; traceback.print_exc()
