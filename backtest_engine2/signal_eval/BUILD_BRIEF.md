# Price-free signal evaluation for the engine - build brief

Point a new session at this file. Everything below is checked, not assumed - sources noted throughout. Things NOT checked are
listed at the end. Written 2026-11-03.

## What we're building

An extension to the backtest engine (`backtest_engine2/`) that evaluates a **ranking signal against an answer column when there
are no prices**: one row per (stock, date), a signal score, the answer the signal tries to predict, and optionally a baseline model
and a group label (country, sector). It reports how well the signal ranks stocks, how much it adds beyond the baseline, how stable
that is block by block, and how fast the ranking changes - under the engine's own discipline (rules written before looking, data
hygiene, time blocks with embargoes, a count of everything tried, sealed holdout years).

Why now: the first Numerai run (`eda-routine/runs/2026-10-29_numerai-v6-confounders`) found five signals on data with no prices.
The engine could not evaluate them: `DataPanel` needs a prices DataFrame as its spine (returns = `prices.pct_change()`), and every
metric in `skills/20-evaluate.md` (`evaluate.run(signal, prices, book_size, cost_bps, ...)`) is P&L-based (IR, return, turnover in
money, margin, drawdown). The only IC recipe in the engine is a table row in `skills/14c-eda.md`; the run implemented its own
(`icengine.py`). If data like this keeps coming, the engine's rules should apply to it too.

## Who's already in this space, checked directly

| Tool | What it is | Real weakness for us | Adoption |
|---|---|---|---|
| **Alphalens Reloaded** (Apache-2.0; fork of Quantopian's) | Factor analysis: IC, quantile returns, turnover, grouped analysis, tear sheets. Documented path `get_clean_factor_and_forward_returns(factor, pricing, ...)`; a separate `get_clean_factor()` exists and a lecture notebook feeds it precomputed forward returns. | Built around returns. No time-block/embargo discipline, no baseline-increment test, no count of tests tried, no sealed holdout. In maintenance mode: "bug, security and compatibility fixes" only. Whether it accepts a bucketed answer column was not confirmed. | 685 stars, 156 forks (GitHub, 2026-11-03) |
| **numerai-tools** (MIT) | Numerai's own scoring helpers: `numerai_corr`, `correlation_contribution`, `neutral_correlation`, `neutral_contribution`, `feature_neutral_corr`, plus submission validation and Signals churn. Inputs are predictions, targets and a neutralizer matrix; the page does not mention prices. | Scores a submission, does not explore or validate research: no blocks, embargoes, K-count, verdicts. Tied to Numerai's scoring definitions. | 49 stars, 21 forks; PyPI 0.7.2 |
| **Qlib** (Microsoft, MIT) | Full quant platform: data, models, backtest. Signal analysis includes IC, cumulative returns by group, signal autocorrelation. | Evaluation relies on price data (Yahoo/OHLCV default). A whole platform, not a small discipline layer. README names no release after v0.9.0 (Dec 2022) as dated. | ~50k stars, 7.9k forks |
| **Our own EDA routine** (`eda-routine/`) | Per-Friday rank IC, incremental IC over a baseline, folds, Newey-West t, K counting, HOLDS/FAILS/CAN'T TELL, sealed TEST. | Not part of the engine; its IC code lives inside one run folder; no reusable module. | Used once (Numerai run 1) |

**Reading:** the pieces exist separately. Nobody combines them with this engine's discipline. The real competitor is our own habit of
re-writing an IC function inside each run folder. Alphalens is the reference for what a signal-analysis tool should show; numerai-tools
is the reference for what Numerai itself calls "contribution" (our "extra score over the benchmark" is the same idea; the exact
formulas were NOT compared - see Not checked).

## How hedge funds do it (why price-free is normal for this step)

Signal quality is first judged by the information coefficient (a rank correlation with realised returns), and only later by a
portfolio simulation with prices and costs:
- Alphalens: IC from `scipy.stats.spearmanr`, then quantile returns, then turnover (docs/tutorials via zipline-trader and QuantRocket mirrors).
- The "fundamental law" IR ~ IC x sqrt(breadth) (Grinold & Kahn; here via Robeco and CFI, secondary sources) links IC to risk-adjusted return, with caveats: approximate, assumes equal skill, ignores transaction costs.
- Numerai scores submissions on correlation with the target plus contribution to its meta model, not on P&L; its fund feeds the combined signal to an optimizer on its own prices (docs.numer.ai; the optimizer detail is a user forum post, not official).

So an IC-style evaluation is standard for the first step. A price-based test is still required before any money is risked.

## The rules that keep this honest (the "never build" list)

The price-free equivalent of the gel-blot patent rule. These are the lines that make the tool safe to trust:

1. **Never output P&L, Sharpe, IR, returns, drawdown or any cost-adjusted figure unless prices were passed in.** On price-free data the word "backtest" is not used; the tool says "signal scoring". There is no cost row and no gross row - not zero, absent. With prices passed (see "Optional prices" below) those figures come only from the existing price engine, never from this tool.
2. **Never let a price-free score read as tradable.** Price-free output carries a fixed line: "no prices, no costs, no capacity: not evidence a strategy makes money." The line is absent only when prices were passed and the price path actually ran.
3. **Effective sample is always reported.** When the answer covers a long window, neighbouring dates overlap (Numerai's 60-day answer overlaps about 12 weeks). The Friday count is never presented as the sample size; the first Numerai run found 145 Fridays behaved like about 18 independent ones.
4. **Sealed years stay sealed.** No strategy statistic is computed on a sealed holdout inside the tool; opening it is a separate, human, once-only act.
5. **No silent assumption about the answer's start date.** Numerai's docs do not say when a target window starts relative to `date`; the tool takes the horizon and embargo as explicit arguments and refuses defaults.

## Optional prices (decided 2026-11-03)

The tool takes an OPTIONAL `prices` argument, so ranking signals can also be tested on data we do have prices for (our own markets), or on
Numerai data if we ever get a price source for it.
- **No prices:** score mode only. No P&L figure can be produced.
- **Prices passed:** the same score evaluation runs first, under the same discipline, and the signal is then routed to the existing price engine (`evaluate.run(signal, prices, ...)`, `DataPanel`) for P&L, cost and drawdown. This tool does not re-implement any of that; it is a thin hand-off.
- **Which answer?** The caller must declare ONE: a supplied answer column, or forward returns derived from the prices at an explicit horizon. The two are never mixed silently. If both exist, the tool also reports how closely they agree (a check that a supplied answer behaves like forward returns).
- **Alignment is explicit:** horizon, embargo, and calendar handling (Friday panels versus trading-day prices) are arguments with no defaults (Rule 5). Mismatched dates are an error, not a silent fill.
- **Out of scope:** matching Numerai's anonymous stock tickers to a price source is its own project (see Scope).

## What to match from the engine, and where this goes further

Match (the engine's own disciplines; each one is walked in the spec interview and gets a verdict: carries over / translates /
drops out / takes an argument): data hygiene and `eda_guard` loading with declared columns and slice bounds; time blocks and
splitters with embargoes (`06`); a registry of what was tried (`11`); EDA decision rules written before running (`14c`); the
per-cell protocol and labelled plots (`PROTOCOL.md`, `cellplot.py`); neutralisation and correlation to existing signals
(`16`, `21`); universe and frequency handling (`13`, `14`); winners/promotion (`22`) in score-only form. Costs (`04`, `17b`),
turnover in money (`18`), risk caps (`03`) and the P&L metrics (`08`, `20`) have no price-free meaning and are expected to drop out
or be replaced - to be settled module by module in the spec.

Go further than Alphalens / numerai-tools, on discipline: a baseline-increment test ("does it add beyond the model we already have"),
per-block verdicts, a K-count, effective-sample reporting, sealed holdouts, and plain-language output with labelled axes.

## Scope (decided 2026-11-03: build everything needed now; no V1/V2 cut; fixes and adjustments come later as versions)

**In scope**
- **Score evaluation.** One panel (stock, date, signal(s), answer, optional baseline, group, quality mask) plus a block definition -> per-date rank IC with mean, spread and t-stat adjusted for overlap -> extra score over the baseline -> top-versus-bottom-third spread of the answer -> signal turnover as rank autocorrelation (no prices needed) -> per-block verdict -> one clean table and labelled plots.
- **Fit mode.** A `Signal` that learns inside a TRAIN or VAL window, seeing only answers already resolved by the date (MODULE_WALK D6). This covers a combiner of a baseline model and add-on signals. A hard guard: sealed blocks are declared on the panel and no fit, score or view call may touch them without the human's one-time unlock tied to a frozen spec's hash.
- **Deflated score** (K-count, `expected_max_sr`, `effective_k`, sign-flip null), **score-form Monte Carlo** (power, validator gate, probes), the **shuffled-signal tripwire**, the trial registry, blocks with purge and embargo.
- **Optional `prices`.** Accepted and validated (alignment, explicit horizon, one declared answer), then handed off to the existing price engine (`PrecomputedAlpha`, `DataPanel`, `evaluate.run`). Nothing price-side is re-implemented here.

**Out of scope (each its own project, decided 2026-11-03)**
- **Portfolio construction and P&L.** The existing price engine owns it; the hand-off builds weights and calls it.
- **Matching Numerai's anonymous tickers to a price source.** A data-identity project (tickers vanish and return, 92 appear under more than one country, `composite_figi` is empty in the training years). Only worth doing if a price source is obtained.
- **Live submission and upload to Numerai.** An operations step (their API), not evaluation.

## Not checked (flagged, not assumed)

- Numerai's data and tournament terms of use for this kind of derivative tooling. Not a legal clearance.
- Exact formulas of `numerai_corr` and `correlation_contribution` versus our "incremental IC"; whether they match was not compared.
- Whether Alphalens' `get_clean_factor` accepts a five-bucket answer column (only a lecture notebook with continuous forward returns was seen).
- The current date and version details of numerai-tools releases (PyPI JSON listing was truncated; 0.7.2 is the version shown).
- Hedge-fund practice beyond the cited secondary sources (CFI, Robeco, tutorial mirrors); the Grinold & Kahn book itself was not read.

## Sources (fetched 2026-11-03)

- Alphalens Reloaded: https://github.com/stefan-jansen/alphalens-reloaded ; docs https://alphalens.ml4trading.io/
- numerai-tools: https://github.com/numerai/numerai-tools ; https://pypi.org/project/numerai-tools/
- Qlib: https://github.com/microsoft/qlib
- Numerai docs: https://docs.numer.ai/ ; forum on the meta model and optimizer https://forum.numer.ai/t/enchantments-reduce-risk-weekly-portfolio-suggestion-and-external-stakes-on-models/3893
- Fundamental law: https://www.robeco.com/en-int/insights/2018/04/fundamental-law-of-active-management-shows-way-to-higher-information-ratio
- Alphalens with precomputed forward returns (lecture notebook): https://www.quantrocket.com/codeload/quant-finance-lectures/quant_finance_lectures/Lecture38-Factor-Analysis-with-Alphalens.ipynb.html
- Engine facts: `backtest_engine2/skills/20-evaluate.md`, `skills/14c-eda.md`, `backtest/data/panel.py`; first Numerai run: `eda-routine/runs/2026-10-29_numerai-v6-confounders/REPORT.md`
