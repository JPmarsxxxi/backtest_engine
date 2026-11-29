# Decisions needed

## What was found

- Rule: A1, Run plan is missing, unknown or blank.
- In plain words: Run plan has missing or unknown fields.
- Found: {'missing': ['realism_limits', 'stretch_length'], 'unknown': []}
- Expected: ['check_type', 'plain_question', 'randomised', 'kept', 'estimand', 'run_count', 'max_failed_share', 'master_seed', 'generator_card', 'learning_window', 'sealed_dates', 'uses_blocks', 'chunk_length', 'comparison_lengths', 'realism_limits', 'stretch_length', 'uses_opened_test_data', 'price_free', 'actor']

## The question

Rule A1 stopped this run. Which of the options below should happen next?

## Options

1. (Recommended) Correct the named field in the plan.
2. Ask the human or the supplied spec for the missing value; do not invent it.
3. Leave this run stopped and record it as unfinished.

Recommendation: option 1. This is a proposal only. No option has been chosen; a human decides.
