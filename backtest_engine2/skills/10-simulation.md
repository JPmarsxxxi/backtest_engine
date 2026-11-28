# Skill 10 — Monte Carlo nulls and simulated paths

> **Read `PROTOCOL.md` and `skills/00-overview.md` first.** Cell-loop and announcement rules in PROTOCOL apply.

> Stage 8 (optional per PROTOCOL §8). Run after Stage 7 metrics and before Stage 9 selection when the user wants to
> know whether the strategy's result could come from data with no edge. Engine source:
> `backtest_engine2/mc_generators/` (generators, selection, `MonteCarloEngine`), `backtest_engine2/mc_standard/`
> (the checks every Monte Carlo must pass), `backtest/engine/batch.py` (the vectorized fast path).

**Changed 2026-11-21 (SPEC_ENGINE Part D).** The old package `backtest/simulation` (8 hand-fitted generators, 3
adapters, `GeneratorValidator`, probes and fingerprints, the old `MonteCarloEngine`, `PathTensorCache`,
`run_until_converged`) was removed: the mc_standard audit (`mc_standard/AUDIT.md`) found its validator, cache and
several adapters gave wrong or misleading answers. A read-only copy is kept for the audit only
(`mc_standard/audit/old_simulation`); never import it. What replaced each piece:

| old | now |
|---|---|
| Gaussian, Permutation, BlockBootstrap, Garch, Multivariate generators | `mc_generators` (gbm, student_t, merton_jump, garch, dcc, regime_switch, iid_resample, permutation, block_bootstrap; panel nulls) |
| `select_generators`, `ProbeBattery`, `fingerprint` | `mc_generators.selection` (diagnose the real data's features, pick the nulls the known-answer record allows) |
| `GeneratorValidator`, thresholds | the known-answer record (`mc_generators/known_answers/RECORD.md`) + tail realism (`MonteCarloEngine.realism`) |
| `MonteCarloEngine` (a strategy over generated paths) | `mc_generators.MonteCarloEngine` |
| `run_until_converged` | `mc_standard.sequential` (Besag-Clifford stopping, built into every null) |
| `AntitheticAdapter` | `mc_standard.errors.antithetic_mean` (analysis only) |
| `run_batch`, `BatchDataView`, `BatchResult`, `panel_from_returns` | `backtest.engine.batch` (moved, unchanged) |
| `HistoricalReplayGenerator`, `PathTensorCache`, Sobol generators, `JumpOverlayAdapter`, `LambertWTailAdapter` | none (AUDIT: replay never rejects, the cache served wrong paths, Merton covers jumps, heavy tails come from student_t / merton_jump / garch / regime_switch / resampling) |

---

## When to load

- Stage 8: testing whether the strategy's edge survives data that has none.
- Any cell that imports `mc_generators`, `mc_standard` or `backtest.engine.batch`.
- Any cell that mentions: generators, synthetic paths, permutation null, bootstrap, Monte Carlo, p-value under a null.

Also load `mc_standard/SKILL.md` (the rules: plan, seeds, errors, sealed data) and `mc_generators/SKILL.md` (every
generator's settings and refusals). This file only wires them to a strategy.

---

## 1. Which tool answers which question

| Question | Tool |
|---|---|
| Could the strategy's return on this block come from returns with no edge? | `MonteCarloEngine.price_nulls` (fixed-signal null; recomputed-signal null when the signal reads prices only) |
| Could a cross-sectional score's rank correlation come from answers with no edge? | `MonteCarloEngine.score_nulls` |
| Which generators may serve as a null on these returns? | `mc_generators.selection.select` (never chosen by hand) |
| Do a null's generated returns have the real data's tails? | `MonteCarloEngine.realism` |
| A set of simulated paths to look at or to run a strategy on | `mc_generators` spec `.fit(...)` + `sample_paths(...)`; then `backtest.engine.batch.run_batch` |
| How many draws? | none to choose: each null stops by `mc_standard.sequential` (h = 10 exceedances or the cap) |

---

## 2. The workflow

1. **Rows.** `r, dates = MonteCarloEngine.train_returns(prices, live)` — log returns on the bars every instrument
   can be priced at; a missing price cuts the row (never filled).
2. **Selection, once, frozen.** `td = mc_generators.selection.train_data(r.to_numpy(), dates=dates,
   learning_window=[dates[0][:10], dates[-1][:10]], sealed_dates=[...], kind="price_path", signal=<weights on the same
   rows>, hold_rows=<hold>, nw_lag=<hold>)`; `selection = select(td, master_seed=<seed>)`; `freeze(selection, folder)`
   writes it with its sha256. The selection diagnoses the data's features and keeps only the nulls whose
   known-answer record holds 5% false alarms on data with those features. No null may be "the best one".
3. **Nulls.** `mce = MonteCarloEngine.from_frozen(folder, sha256, workers=4)` (or `MonteCarloEngine(selection)` in a
   notebook); `out = mce.price_nulls(r, {"book": W}, block="1Y", fit_only="2Y", k_cum=K, bars_per_year=252)`. Each
   null is refitted on the rows before each block only (walk forward), draws until its sequential stop, and gives one
   p-value per block beside the 5% and the K-deflated (Sidak) lines.
4. **Tails.** `out["realism"] = mce.realism(r, draws=50, block_length=<rows per tail block>, stretches=8)`.
5. **Report.** `body = mce.save("results.json", out)`; `mce.tables(out)`; `mce.report_md(body)` — generated
   wording, every null on every block, no combined number, no verdict word.

---

## 3. `MonteCarloEngine` (`mc_generators/engine.py`)

| member | what it does |
|---|---|
| `MonteCarloEngine(selection, sha256=None, workers=1)` / `.from_frozen(folder, sha256, workers)` | wraps a frozen selection; `from_frozen` refuses a changed file |
| `train_returns(prices, live=None)` (static) | rows the nulls redraw |
| `answer_panel(answer, signal)` (static) | panels: assets with an answer and a signal on every date |
| `weights_into_rows(weights, rows_index)` (static) | the position held INTO each row (what earns its return) |
| `reads_prices_only(fn, data, real_weights, price_key)` (static) | may null (b) run? (the signal must give its real output from the prices alone) |
| `price_nulls(returns, books, *, block, fit_only, k_cum, bars_per_year, recompute=None)` | every null on every block per book; `recompute={"signal_file", "function", "prices", "price_key"}` adds null (b) |
| `score_nulls(answer, signals, block_ranges, *, k_cum, bars_per_year)` | panel nulls, one design per signal |
| `realism(returns, *, draws, block_length, stretches)` | tail check per selected null (section 4) |
| `save(results_path, out, label=None)`, `tables(out)`, `report_md(body)` | results.json section, tables, report section |

Statistic (S3): the book's gross return per bar, mid to mid (positions held into a bar × that bar's simple return).
Costs are excluded on purpose: the null tests the signal, not the venue.

---

## 4. Tail realism

`realism` fits each selected null on all the rows given, draws `draws` series, each as long as one stretch of the
real data (like for like), and compares each column with the real one through `mc_standard.realism.check_realism`: the tail shape xi of block maxima decides (0 =
normal-like tails, about 1/3 for t(3); the tail index is 1/xi when xi > 0, and a normal-like tail has none, which is
why the shape is compared), excess kurtosis is shown only. The limits are the real data's own range of xi across
`stretches` equal stretches (with 8, a null whose tails truly match lands outside with probability 2 x 0.5^8, about
0.8%; 0 of 60 normal series were flagged against a normal null). The result says "tails matched", "TAILS NOT MATCHED" or why it was not checked. A
mismatch is reported, never a stop; a Lambert W generator is added only if this check shows real tails being missed
(SPEC_ENGINE E3).

---

## 5. Generated paths directly

```python
from mc_generators import sample_paths
from mc_generators.selection.select import null_variants
from mc_generators.selection.walk_forward import make_spec
for name, variant, settings in null_variants(selection):
    fitted = make_spec(name, settings).fit(r.to_numpy(), weights=None, dates=dates, sealed_dates=[],
                                           learning_window=[dates[0][:10], dates[-1][:10]])
    paths = sample_paths(fitted, master_seed=0, namespace=name, n_paths=20, n_steps=500, workers=1)  # log returns
```

`sample_paths` returns LOG returns `(n_paths, n_steps, n_assets)`; `np.expm1(paths)` gives simple returns for
`backtest.engine.batch.run_batch(strategy, paths, assets=..., dates=..., warmup_bars=..., initial_capital=...)`,
which needs `Strategy.generate_weights_batch` and skips costs, liquidity and risk (exploration only).

---

## 6. Minimal valid cell — Stage 8

### 6.1 The strategy's book against no-edge nulls

```python
import mc_generators.selection as SEL
from mc_generators import MonteCarloEngine

W = result.weights                                            # the Stage-4 single-path run, fraction of equity
r, dates = MonteCarloEngine.train_returns(panel._prices[list(W.columns)])
td = SEL.train_data(r.to_numpy(), dates=dates, learning_window=[dates[0][:10], dates[-1][:10]], sealed_dates=[],
                    kind="price_path", signal=W.reindex(r.index).fillna(0.0).to_numpy(), hold_rows=21, nw_lag=21)
selection = SEL.select(td, master_seed=0)
mce = MonteCarloEngine(selection, workers=4)
out = mce.price_nulls(r, {"book": W}, block="1Y", fit_only="2Y", k_cum=K, bars_per_year=252)
out["realism"] = mce.realism(r, draws=50, block_length=21, stretches=8)
for name, t in mce.tables(out).items():
    print(name); print(t.to_string(index=False))
print(mce.report_md({**out, "no_null": selection["no_null"]}))
```

State `hold_rows` / `nw_lag` (the strategy's holding horizon in bars), `block`, `fit_only` and `K` from the spec or
the user; they have no defaults. `trend_following_gold` cell 12 (`tfg_cell_12_mc.py`) is a worked example.

---

## 7. Common mismatches — surface these by default

| Spec says | Now | Question to ask |
|---|---|---|
| "Run Monte Carlo with 10000 paths" | Each null stops sequentially (h = 10 or the cap). | Is a fixed count needed for another reason? Otherwise the sequential stop is the answer. |
| "Use generator X" | The selection decides from the known-answer record. | Surface it; a null the record does not allow on these features is not run, with its reason. |
| "Combine the p-values" / "which null is best?" | Never: each null stands on its own (S5). | Report every null on every block. |
| "Validate the generator first" | The known-answer record + tail realism. | Show both. |
| "Use a GAN / Lambert W tails" | Not built (QuantGAN deferred, SPEC 5.1b; Lambert W only if tails are missed, E3). | Surface. |
| "Skip costs for speed" | `run_batch` (no costs) is exploration only; the nulls exclude costs by design. | Final results keep costs on the single path. |

---

## 8. What NOT to do

- **Do not import `backtest.simulation`** (removed) or the audit copy.
- **Do not hand-pick generators** or drop a null because its p-value is inconvenient.
- **Do not fit a null on the block it tests** — `price_nulls` refits on the rows before each block; keep it that way.
- **Do not read a null's p-value as evidence of an edge** without its K-deflated line and its tail realism.
- **Do not combine, average or rank the nulls.**
- **Do not treat `run_batch` output as cost-inclusive.**
