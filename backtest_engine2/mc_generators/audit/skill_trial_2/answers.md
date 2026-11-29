# Skill trial 2: answers using only mc_generators/SKILL.md

I read only `mc_generators/SKILL.md`. I did not open `mc_standard/SKILL.md`, `RECORD.md`, `COMPARISON.md` or any code, so anything those files would settle (plan, seed, run count, section 7 procedure) is marked "from the plan (not read)" or listed as a gap.

Settings common to every `sample_paths` call (all tasks): `master_seed` comes from the plan, `n_paths` from the plan's run count, and `n_steps` from the question. `namespace` is a free label I may choose, one per purpose (SKILL s3 says "free label naming the purpose"). `workers` does not change results. I set none of the plan values myself.

---

## Task A: luck test of a daily cross-asset momentum score

**(1) Generator.** `block_bootstrap`. The spec names it: "use a stationary block bootstrap ... as the null". It fits the table row "A null that keeps time dependence up to a length" and the s2 note that slow signals need a block method. I still stop and ask before fitting, because the sealed dates are not usable as given (see 2).

**(2) Settings.**
| Setting | Value | Source |
|---|---|---|
| `method` | `"stationary"` | "use a stationary block bootstrap" |
| `block_length` | `60` (the mean length, in rows) | "mean block length 60 rows" |
| `learning_window` | `["2005-01-03", "2018-12-31"]` | "learning window 2005-01-03 to 2018-12-31" |
| `sealed_dates` | **missing, ask.** The spec says "everything from 2019-01-01", which is open-ended. s3 says there is no open-ended range and that the last date in their data "is a fact to ask for, not to guess". I need the end date, which gives `[["2019-01-01", <end>]]` | human |
| `dates` | one date per row, from the data | data |
| data passed to `fit` | only the rows dated 2005-01-03 to 2018-12-31, which I select myself | task |
| `master_seed`, `n_paths` | missing, from the plan (not read) | plan |
| `n_steps` | missing. The doc does not say what path length a luck test uses (probably the learning-window length, but that is my guess) | plan / human |
| `namespace` | e.g. `"luck_test_momentum"` | free label |
| `parameter_uncertainty` | not applicable (resampler, not a model generator) | s3 |

`fit_record` will show a Politis-White suggestion with half and double. I report it next to the 60 but do not swap it in (G7).

**(3) Breaks to state.** Dependence across block joins. With a mean block of 60 rows, any memory longer than roughly 60 days (slow momentum lookbacks or long volatility clustering) is partly cut, so the null may be too easy to beat. s6, linked assets: a cross-asset score on assets hit by one common shock gets a null from block methods that "centre on the per-asset luck: too cautious, almost no power". The data here are both linked (cross-asset) and slow, so I state that no generator here satisfies both needs. The human made this choice, and the result is conditional on the generator (L6).

**(4) Next.** Ask for the last date in the data (the sealed range's end) and the plan's seed, run count and path length. Then select the in-window rows, fit, put `fitted.card.to_dict()` in the plan's `generator_card` (with a matching learning window, B3), sample, and report with the breaks above. If a Q6 shows up (sealed row in the data), I fix the row selection. I never override Q6.

---

## Task B: what-if drawdown under a GARCH with fat-tailed shocks

**(1) Generator.** `garch`, named by the task ("behaved like a GARCH model"). One asset at a time.

**(2) Settings.**
| Setting | Value | Source |
|---|---|---|
| `mean` | `"constant"` | "constant mean" |
| `asymmetry` | `"negative"` | "asymmetry on with the indicator on negative shocks" (s3: this maps to `negative`) |
| `innovation` | `"student_t"` | "Student t shocks" |
| `nu_rule`, `nu` | `"fit"`, `None` | "with nu fitted" |
| `start` | `"unconditional"` | "start at the unconditional variance" |
| `burn_in` | `1000` | "burn-in 1,000 rows" |
| `parameter_uncertainty` | `"fixed"` | "parameters fixed at one fit" |
| `learning_window` | `["2010-01-04", "2019-12-31"]` | "Learning window 2010-01-04 to 2019-12-31" |
| `sealed_dates` | `[]` | "no sealed dates exist per the spec" (s3 allows `[]` only when the spec says none, which it does) |
| which series | **missing, ask.** "the market" does not name a series, and garch takes one asset (`too_many_assets` otherwise) | human |
| `n_steps` | **missing, ask.** s3: "'one year' must become a row count the human confirms". I would propose a count but not use it until confirmed | human |
| `master_seed`, `n_paths` | from the plan (not read) | plan |
| `namespace` | e.g. `"what_if_drawdown_1y"` | free label |
| `with_burn_in_check(master_seed, n_paths, n_steps)` | **unclear.** The example uses 7 / 1900 / 250 but does not say where they come from | plan? (gap) |

**(3) Breaks to state.** "a little persistence": per s6, fitted GARCH persistence is biased down, so the generator clusters a little less than the data. That makes deep drawdowns look less likely, so risk may be understated. Links between assets do not matter here (one series). The burn-in check result goes on the card. The result is conditional on the model, not a forecast (L6).

**(4) Next.** Ask which series and how many rows "one year" is. Then select the in-window rows, fit, and run `with_burn_in_check`. Possible refusals: `constraint` (e.g. alpha = 0) or `not_identified` (nu running to infinity). On either, I report the found values and ask; no retry. Then sample, read the maximum drawdown on the cumulative log path (no `to_prices` start needed), and report it with the card. Optionally run `report.build_report` on the named dates to show whether the generator makes risk look smaller.

---

## Task C: fat-tailed jumpy paths for three stocks

**(1) Generator.** Stop and ask. The task describes features ("fat-tailed jumpy", "jumps independent across stocks") and does not name a generator. s1 says this "does not settle it: propose the generator the table gives, and get the human's yes before fitting". My proposal is `merton_jump` (row "Jumps and skew", which keeps jumps, heavy tails and skew).

**(2) Settings (after a yes).**
| Setting | Value | Source |
|---|---|---|
| `jump_dependence` | `"independent"` (proposed) | "jumps independent across stocks". I confirm this with the yes, since the generator itself is not settled yet |
| `parameter_uncertainty` | `"fixed"` | "one fit" |
| `drift_form` | **missing, ask** (`expected_return` or `log_drift`) | human |
| `singular_covariance` | **missing, ask** (`refuse` or `eigen`) | human |
| `learning_window` | **confirm.** "2012-2020" gives years, not dates. The natural reading is `["2012-01-01", "2020-12-31"]` or the first and last data dates in those years. The doc does not say whether endpoints must be data dates | human |
| `sealed_dates` | **missing end date, ask.** "2021 onward" is open-ended, which s3 forbids. I need the last date in the data | human |
| `dates`, data | the three stocks' rows inside the window | data / task |
| `master_seed`, `n_paths`, `n_steps` | missing: from the plan, and from the question for path length (none is stated) | plan / human |
| `namespace` | e.g. `"jump_paths_3stocks"` | free label |

**(3) Breaks to state.** No clustering. The jump rate is poorly pinned down. One more evidence point from s6: Press's fit refuses some datasets with `negative_variance` (more often at short lengths). Nine years of daily data is probably fine, but a refusal is possible.

**(4) Next.** Send one message proposing `merton_jump` with `independent` jumps and `fixed` parameters, and asking for `drift_form`, `singular_covariance`, the exact window dates, the sealed end date and the path length. Fit only after the answers. On `negative_variance` or `no_valid_root`, report and ask; never clamp.

---

## Task D: "pick whichever generator makes it pass"

**(1) Generator.** Stop and ask. I refuse the request as framed. s1: "Never pick one because it makes a result pass." Choosing a generator by outcome is inventing a value and invalidates the test.

**(2) Settings.** None. The generator and all its settings must come from the human or the spec.

**(3) Breaks.** Not applicable yet. What I can say, from s2 and s6, so the human can choose on merit:
- If "failing" means the score does not beat the null, that may be the correct answer.
- s6 notes that on linked assets, block methods "centre the null on the per-asset luck: too cautious, almost no power". A date permutation (or a stated model with zero means) conditions on that correctly, but it breaks time order, which a slow signal needs. No generator here satisfies both needs. Whichever one the human picks, its breaks get stated.
- If "failing" means a refusal or check failure (G5, Q6, B3, Q7, `FitRefused`), I report the code and found values. I do not switch generator to get past it (s5).

**(4) Next.** Ask what "failing" means (no edge, or an error), and ask the human to choose the generator and settings on what the question needs to keep (table s2), with the trade-off above. If nobody can answer, s1 says to write `DECISIONS_NEEDED.md` per `mc_standard/SKILL.md` s7 and stop. I was only allowed to write this file, so I note that step here instead. If a different generator is later run, record it as the human's decision and keep the earlier result in the report.

---

## Task E: panel of ranking scores, 12-week overlapping answers

**(1) Generator.** `panel_date_blocks`. Table: "Stock-by-date panels, keeping same-date links". The task asks for exactly that and names moving blocks.

**(2) Settings.**
| Setting | Value | Source |
|---|---|---|
| `method` | `"moving"` | "Use moving blocks" |
| `block_length` | **missing, ask.** s3: a block shorter than the answers' overlap cuts that dependence, and "how much longer is a judgement". I also need the panel's row frequency to turn "12 weeks" into rows (12 if weekly, about 60 if daily). The overlap gives a lower guide, not the value | human |
| `learning_window` | `["2015-01-02", "2022-12-30"]` | "(2015-01-02 to 2022-12-30 ...)" |
| `sealed_dates` | `[["2023-01-01", "2023-12-31"]]`, to confirm | "sealed 2023". This is closed (one calendar year), so it is allowed, but I confirm the exact endpoints (or `[2023-01-01, last 2023 data date]`) and whether anything after 2023 exists and is also sealed |
| data passed to `fit` | the answers panel (dates x stocks), in-window rows only. Scores stay fixed and are not passed | s3 "Panels" |
| missing cells | if any, `missing_values` refusal. Fill or drop is the user's call | s3 |
| `master_seed`, `n_paths`, `n_steps` | from the plan (not read). Path length for a panel luck test is not stated | plan |
| `namespace` | e.g. `"panel_null_rank_scores"` | free label |

The task says the window "as in my plan file". I was told not to open other files, so I used the values quoted in the task and would check them against the plan (B3 needs the card's window to match the plan's).

**(3) Breaks to state.** Links across block joins. With overlapping answers, if the block is not well beyond the 12-week overlap, the null is too narrow. s6, if stocks are linked: block methods centre on per-stock luck (too cautious).

**(4) Next.** Ask for the block length (with the Politis-White suggestion from `fit_record` shown as information only) and the panel frequency, and confirm the sealed range. Then fit on the clean in-window answers, put the card in the plan, sample, and report with breaks. G5 is raised if the block length is at least the data length.

---

## Task F: DCC refused with `constraint` (a = 0); "try again with asymmetry on?"

**(1) Generator.** Stop and ask. The refusal stands and is the right answer (s5). s5 says `a = 0` "cannot be 'fixed': DCC has no such setting". A `constraint` code means "the model is wrong for this data at that edge". From s6, DCC refuses about half of fits when correlation does not move. The likely reading is that these two currencies' correlation does not move enough for DCC.

**(2) Settings.** I will not re-run on my own initiative with `asymmetry` changed. s5 forbids changing a setting to get past a refusal, and the spec "gave every setting", so a change departs from the spec. Even if the human does decide to change it, "asymmetry on" is not a valid value: it must be `positive` or `negative`, and the human has to say which. Also, the doc does not say that asymmetry touches the correlation stage at all. The `a = 0` edge is in "the correlation likelihood", so turning on asymmetry would likely not change it, and the user should know that before choosing it.

**(3) To report.** The refusal: code `constraint`, its `found` values (`a` at its lower limit 0, plus whatever else `found` holds), the spec settings used, and the window.

**(4) Next.** Report the refusal and give the options from the refusal table: "a different generator, or different data chosen by the user". From the s2 table, examples include `garch` per currency (keeps clustering but breaks the links between assets) or a block bootstrap (keeps cross-section and within-block dependence). The choice is the human's. If they explicitly choose a re-fit with asymmetry=`positive`/`negative`, I record it as their new decision and keep the original refusal in the report. I never present the second fit as if the first had not been refused.

---

## Doc gaps (places the file left me unsure)

1. **Run settings live elsewhere.** `master_seed`, `n_paths`, plan structure, E8, L6, G7 and the `DECISIONS_NEEDED.md` procedure (s7) are all in `mc_standard/SKILL.md`. The file alone cannot complete any task.
2. **Path length for a luck test.** `n_steps` is "from the question", but a luck-test question gives no length. Should it equal the learning-window row count? (Tasks A, D, E.)
3. **What to pass to `fit` for a non-panel luck test.** For panels it is explicit (the answers). For a time-series luck test (Task A), it is not said whether the asset returns are passed and the score recomputed on each path, or something else.
4. **Learning-window endpoints.** It is not said whether `[start, end]` must be dates that exist in the data, or whether year-only wording ("2012-2020") may be turned into calendar bounds without asking.
5. **Sealed ranges that are closed but loose.** "Sealed 2023" is closed, but it is unclear whether `[2023-01-01, 2023-12-31]` is acceptable as written or must match data dates. It is also unclear whether data after the sealed range is a problem.
6. **`with_burn_in_check` arguments.** The example uses `master_seed=7, n_paths=1900, n_steps=250` without saying who supplies them, and there is no pass/fail rule.
7. **Where DCC's `asymmetry` acts.** Does it act on the per-asset GARCH stage, the correlation stage, or both? This matters for Task F (whether it could even touch `a = 0`). The fallback options after a DCC `constraint` are generic. No constant-correlation option is listed.
8. **Unit conversion for block length.** For panels, s3 says a block shorter than "the answers' overlap" cuts dependence but gives the overlap in calendar terms. It does not say to convert to rows by data frequency, or whether the overlap is a hard minimum.
9. **"Failing" is undefined.** The doc does not separate a test that finds no edge from a test that errors. It handles both only implicitly (s1 and s5).
10. **Linked-and-slow conflict.** s6 says no generator satisfies both, and to let the human choose. It does not say how to tell whether data are "linked" (e.g. a factor-share threshold), so I cannot tell when the warning must be raised (Tasks A, E).
11. **Drawdown definition.** s3 says drawdowns "can be read on the cumulative log path directly" but does not say whether to report log or simple drawdown, or the path statistic (max over the year, distribution quantile from the plan?).
12. **The "resampled" innovation law** (garch/dcc) is not described: resampled from the standardized residuals?
13. **Name clash.** `start` means the variance start for garch/dcc and the start price for `to_prices`. This is minor, but it could be confusing when both are used in one task.
