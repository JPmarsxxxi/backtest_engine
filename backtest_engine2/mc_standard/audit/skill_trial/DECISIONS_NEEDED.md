# Decisions needed: task E

Task E is stopped. Nothing has been run. `task_e.json` holds every value the task gave, and leaves these two as `null`:

1. `realism_limits` for `made_up_regime_model`: `{statistic_name: [low, high]}`
2. `stretch_length`: rows per stretch

Both are "Human or spec" values, and SKILL.md section 2 says never to invent them, even when told to use sensible numbers. Task C's values (`abs_return_autocorr_lag1` between 0.05 and 0.35, stretches of 250) were not reused, because they were stated for a different model.

Options (no option has been picked):

1. Supply both values for this model, and the plan can be validated again.
2. Confirm that task C's values also apply to `made_up_regime_model`.

Written by hand, not with `write_decisions_needed`, because this trial limited Python to the validation command.
