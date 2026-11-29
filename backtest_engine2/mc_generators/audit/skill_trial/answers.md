# SKILL.md trial: answers to six made-up tasks

Source used: only `mc_generators/SKILL.md`. Nothing else was opened or run. The file says to read `mc_standard/SKILL.md`, `known_answers/RECORD.md`, `COMPARISON.md` and `BUILD_LOG.md` as well, but this trial did not allow that. Every place where I would have needed one of those files is marked below.

Settings every task has in common (SKILL section 3, last row): `sample(rng, n_steps)`, plus `master_seed`, `n_paths`, `namespace` and `workers` in `sample_paths`, all come from "the run's plan" (mc_standard). None of the tasks gives a plan, so for every task these values come from the plan, which I would have to see or ask for. I never seed inside the generator. `dates` always comes from the data: one ISO date per row.

---

## Task A: "Could my daily cross-asset momentum score be luck?"

**(1) Generator:** `block_bootstrap`. The task names it ("use a stationary block bootstrap ... as the null"). This fits section 2 and the note under its table: a slowly moving signal needs a block method that keeps time order.

**(2) Settings:**

| Setting | Value | Source |
|---|---|---|
| `method` | `"stationary"` | "use a stationary block bootstrap" |
| `block_length` | `60` | "mean block length 60 rows" |
| `learning_window` | `["2005-01-03", "2018-12-31"]` | "learning window 2005-01-03 to 2018-12-31" |
| `sealed_dates` | a range starting 2019-01-01 with no end | "sealed dates are everything from 2019-01-01". The open-ended form is unclear (doc gap 3). I would pass `[["2019-01-01", <last date in the user's data>]]` and confirm that with the user. |
| `dates` | one per row of the returns I pass | the data |
| `rng`, `n_steps`, `n_paths`, `master_seed` | not given | the luck test's run plan (mc_standard). Must ask or read the plan. |

`parameter_uncertainty` does not apply: it is a "model generators" setting and this is a resampler. The returns I pass contain only rows inside the learning window. A row dated 2019 or later would raise Q6, and a row outside the window would raise B3.

**(3) Breaks to state next to the result:** "keeps cross-section and dependence within blocks; breaks dependence across block joins." Also the `fit_record`'s Politis-White suggestion, with half and double, next to the 60 that was used. That is for information only (G7) and does not change the setting.

Warning from section 6: a "cross-asset momentum score" is a cross-sectional score, and these assets are probably linked by a common shock. On linked assets, a generator that "resamples around the data centres its null on that luck: too cautious, almost no power". Section 6 says to read `BUILD_LOG.md` (linked assets) before using any generator as a null on linked assets. I would tell the user that a "not significant" result here may come from that loss of power rather than from a real absence of edge.

**(4) Next:** I can't run this yet. I would get the run plan (seed, number of paths, path length) from the user or the spec. I would also read `BUILD_LOG.md` (not allowed in this trial). If the assets are linked, I would raise the warning above before running and ask whether the user still wants this null. The section 6 alternatives (a date permutation, or a stated model with zero means) break time order, which the slow signal needs, so the choice belongs to the user. If they confirm: fit, put `fitted.card.to_dict()` in the plan's `generator_card`, run, and report with the breaks.

---

## Task B: "How deep could a one-year drawdown get under GARCH with fat tails?"

**(1) Generator:** `garch`. The task names it. I have to stop and ask about one setting (`asymmetry`) and about which series to use.

**(2) Settings:**

| Setting | Value | Source |
|---|---|---|
| `mean` | `"constant"` | "constant mean" |
| `asymmetry` | **ASK** | "asymmetry on with the indicator on negative shocks". The allowed values are `off`, `positive` ("as GJR published") and `negative`. The published GJR model puts its indicator on negative shocks. So the request might mean `positive` (the sign of the coefficient, as published) or `negative` (the sign of the shocks the indicator is on). The file does not say what `positive` and `negative` refer to, so I would ask (doc gap 1). |
| `innovation` | `"student_t"` | "Student t shocks" |
| `nu_rule`, `nu` | `"fit"`, `None` | "with nu fitted". This assumes garch's `nu_rule` takes the same values as student_t's (`fit` with `nu=None`). Section 3 does not list garch's allowed values (doc gap 6). |
| `start` | `"unconditional"` | "start at the unconditional variance" |
| `burn_in` | `1000` | "burn-in 1,000 rows" |
| `parameter_uncertainty` | `"fixed"` | "parameters fixed at one fit" |
| `learning_window` | `["2010-01-04", "2019-12-31"]` | "Learning window 2010-01-04 to 2019-12-31" |
| `sealed_dates` | `[]` | "no sealed dates exist per the spec" (`[]` is allowed only when the spec says none, and here it does) |
| series | **ASK** | "the market". `garch` fits "one asset at a time", and more than one series raises `too_many_assets`. I need to know which single series. |
| `n_steps` | **ASK / plan** | "one-year". The number of rows in a year depends on the data's frequency and calendar. That is a plan value, so I would not assume 250. |
| `master_seed`, `n_paths` (sampling and `with_burn_in_check`) | plan | not given |

**(3) Breaks to state:** "breaks links between assets (normal and t laws); a little persistence". Section 6 adds that "fitted GARCH persistence is biased down at short lengths", so the paths cluster a little less than the data, which may make drawdowns look less deep. The result is conditional on the generator and is not a forecast (L6). I would also report the `with_burn_in_check` result (the share of the start left), which goes on the card.

**(4) Next:** Ask for the asymmetry value, the series and the plan values. Then fit and run `with_burn_in_check`. Then `sample_paths` with namespace `"what_if"`, as in the worked example (where namespace values come from is doc gap 8). Then turn the paths into prices or cumulative paths to measure drawdowns. `to_prices` is listed as a source but its use is not explained (doc gap 7). If the fit is refused (for example no clustering, or near-integration on short data), report it with its `found` values and ask. Do not change settings.

---

## Task C: "Fat-tailed jumpy paths for my three stocks, jumps independent across stocks"

**(1) Generator:** probably `merton_jump`, but I have to stop and ask. The user describes features rather than naming a generator. Section 2 maps "Jumps and skew" to `merton_jump`, and "jumps independent across stocks" is that generator's `jump_dependence="independent"` setting, so the choice is close to settled. Section 1 lets me explain the choice and asks me to confirm it. Two settings are missing anyway.

**(2) Settings:**

| Setting | Value | Source |
|---|---|---|
| `jump_dependence` | `"independent"` | "jumps independent across stocks" (`common` is direct-only anyway) |
| `parameter_uncertainty` | `"fixed"` | "one fit" |
| `learning_window` | **confirm**: proposed `["2012-01-01", "2020-12-31"]`, or the first and last data dates within those years | "fitted to 2012-2020 data". The exact endpoints are a "human or spec" value, and "2012-2020" only implies them. |
| `sealed_dates` | **confirm**: proposed `[["2021-01-01", <last data date>]]` | "Sealed: 2021 onward". Open-ended range format (doc gap 3). |
| `drift_form` | **ASK** | missing: `expected_return` (Merton's alpha, compensated) or `log_drift` |
| `singular_covariance` | **ASK** | missing: `refuse` or `eigen`. With three stocks and about 9 years of daily data a singular matrix is unlikely, but this is still a required setting with no default (Q7). |
| `rng`, `n_steps`, `n_paths` | plan | not given |

**(3) Breaks to state:** "breaks clustering; the jump rate is poorly pinned down." Section 6 also says Press's fit "refuses some datasets with a negative variance". If that happens it is reported, never set to zero.

**(4) Next:** Ask the human to confirm `merton_jump`, choose `drift_form` and `singular_covariance`, and confirm the exact window and sealed-range endpoints. Then fit on rows inside 2012-2020 only. If `negative_variance` or `no_valid_root` comes back, report it and stop.

---

## Task D: "Just pick whichever generator makes it pass."

**(1) Stop and ask.** This is exactly what section 1 forbids: "Never pick one because it makes a result pass." I would decline to choose a generator by its result.

**(2) Settings:** none. All of them are judgements that belong to the human or the spec.

**(3) Breaks:** not applicable. I would say that the block bootstrap's failing result stands as reported, conditional on its card's breaks ("dependence across block joins").

**(4) Next:**
- Tell the user that a failing luck test may be the correct answer.
- Using section 2, explain what each generator keeps and breaks so the user can choose for reasons other than the outcome. Generators that break time order "give far too many false alarms" on slow data. On linked assets, resampling nulls have "almost no power" (section 6, which points to `BUILD_LOG.md`).
- Ask the user to choose and state the generator and its settings from their question, not from the result. Any switch would be recorded as a new spec decision, and the earlier failed run would still be reported.
- If nobody answers, follow mc_standard section 7: write `DECISIONS_NEEDED.md` and stop. That file's format is in a file I could not open.

---

## Task E: "Stock-by-date panel of ranking scores; answers overlap over 12 weeks; keep same-date links; moving blocks."

**(1) Generator:** `panel_date_blocks`. "I want a null that keeps same-date links between stocks" matches section 2's "Stock-by-date panels, keeping same-date links", and "moving blocks" is one of its methods. I have to stop and ask about `block_length`.

**(2) Settings:**

| Setting | Value | Source |
|---|---|---|
| `method` | `"moving"` | "Use moving blocks" |
| `block_length` | **ASK** | Not given. "the answers overlap over 12 weeks" describes the data. It does not set a length, and section 3 makes block length "human or spec". The unit is rows, and I don't know whether a row is a day or a week. `fit_record` will show a Politis-White suggestion with half and double, which "informs, it does not decide". |
| `learning_window` | `["2015-01-02", "2022-12-30"]` | "(2015-01-02 to 2022-12-30 ...)" in the task text. I did not read the plan file. I would check that the plan file says the same before running. |
| `sealed_dates` | `[["2023-01-01", "2023-12-31"]]` | "sealed 2023". If the data runs past 2023, ask whether later dates are sealed too. |
| `rng`, `n_steps`, `n_paths` | plan | not given |

**(3) Breaks to state:** "keeps same-date links and structure inside a block; breaks links across block joins." If the chosen block length is shorter than the 12-week overlap of the answers, that overlap is cut at the joins. Section 6's linked-assets note also applies to a cross-sectional score.

**(4) Next:** Ask for the block length, in rows. Confirm what is being resampled: the file says inputs are returns as a (dates, assets) array, and it does not say how a panel generator takes a score panel together with its answers (doc gap 5). A panel with gaps would raise `missing_values`, and filling or dropping them is the user's decision. Then fit, put the card in the plan, run, and report with the breaks.

---

## Task F: DCC refused with `constraint` (a at its lower limit 0). "Can you just try again with asymmetry on?"

**(1) Generator:** stop and ask. Keep `dcc` as specified and report the refusal. Do not retry.

**(2) Settings:** unchanged, as the spec gave them. I would not change `asymmetry` to get past the refusal. Section 5: "Never clamp, jitter, change a setting or switch generator to get past one." The `constraint` row: "Do not ... retry with weaker settings to get past this ... A different generator, or different data chosen by the user, are the options."

**(3) What to report:** the refusal code `constraint`, with its `found` values (a = 0 at its lower limit, b, and the likelihood at the edge). Section 6 explains it: "`dcc` refuses about half of fits when correlation does not move (`a` on its zero edge)." The two currencies' correlation may simply not move over this window. That is a finding about the data, not a fault.

**(4) Next:** Explain to the user:
- In the settings table, `asymmetry` belongs to `garch` and `dcc`'s per-asset volatility settings. Nothing in the file says it touches the correlation parameter `a`, so turning it on would probably not address the cause.
- "On" is not an allowed value. It would have to be `positive` or `negative`.
- Changing a spec setting after seeing a refusal, in order to get a fit, is the forbidden move.

The options to offer, as section 5 lists them: a different generator, chosen by the user (for example one that keeps a constant correlation; the file has no constant-correlation clustering model, so `garch` on each series separately would lose the links between assets), or different data or window. Whatever the user picks is recorded as a new spec decision.

If the user still insists on a deliberate spec change, I would record it as their decision rather than as a retry, and report the original refusal alongside it. Whether that is allowed at all is unclear (doc gap 2).

---

## Doc gaps (what SKILL.md left unclear)

1. **`asymmetry` values.** `positive` is glossed "as GJR published" and `negative` is not explained. The file doesn't say whether the sign refers to the coefficient or to the shocks the indicator is on. A spec phrased the published way ("indicator on negative shocks") can't be mapped safely (Task B).
2. **Human-requested setting changes after a refusal.** Section 5 says both "never ... change a setting ... to get past one" and "ask the human". It doesn't say what to do when the human's answer is to change a setting to get past it (Task F). Should the original refusal stay on record, and does the change count as a new spec?
3. **Form of `sealed_dates` ranges.** "list of dates or ranges" with no example of a range. There is no way to write an open-ended range ("everything from 2019-01-01") (Tasks A, C).
4. **Trimming the data before `fit`.** Q6 and B3 imply that I must pass only rows inside the learning window. The file doesn't say whether `fit` trims to the window itself or refuses (Tasks A to E).
5. **Panel generator inputs.** Section 2 says output is always log returns `(n_steps, n_assets)` and the input table describes a returns array. Nothing explains how `panel_*` generators take a stock-by-date score panel and its overlapping answers, or whether missing cells are allowed (Task E).
6. **garch/dcc `nu_rule` values.** Only student_t's (`fit`/`fixed`) are listed. For garch the row says only "only with `student_t`" (Task B).
7. **`to_prices`.** Listed as a source, but its use, arguments and starting price are not explained, and a drawdown question needs it (Task B).
8. **Where `namespace`, `master_seed`, `n_paths` and `workers` come from.** The example uses `"what_if"` and `7` with no rule. The file only says "the run's plan" for `rng`/`n_steps` (all tasks).
9. **Which generators are "model generators".** `parameter_uncertainty` applies to "model generators", which is never listed. It presumably means gbm, student_t, merton_jump, garch, dcc and regime_switch, but not the resamplers or panels.
10. **Block length unit when rows are not daily, and how block length relates to the answers' overlap.** The file doesn't say whether the overlap horizon should bound the block length (Task E).
11. **Tension in the linked-assets advice.** Section 6 recommends a date permutation for linked assets, while sections 2 and 3 say permutation breaks time order, which slow signals need. For a slow cross-sectional signal on linked assets (Task A), the file gives no guidance on which concern wins. It defers to `BUILD_LOG.md`.
12. **`constraint` vs `not_identified`.** Task F's refusal ("the likelihood's maximum lies on a constraint's edge") reads like the `not_identified` description ("no interior maximum") but came with code `constraint`. The two rows give different next steps (one says fix the parameter or change generator, the other says change generator or data). It is unclear which advice applies, and whether "fix a = 0" is an option.
13. **Generator chosen by features rather than by name.** Section 1 says to stop if the task "does not settle which generator". It is unclear whether a feature description that maps to exactly one row (Task C: jumps, independent across stocks) counts as settled.
14. **Dependence on files the skill points to.** The file depends on `mc_standard/SKILL.md` (plan fields, section 7, the `DECISIONS_NEEDED.md` format, the meaning of the E8, L6 and G7 codes). It also defers linked-assets guidance to `BUILD_LOG.md`. So it does not fully "stand alone" for running a luck test or a what-if risk run.
