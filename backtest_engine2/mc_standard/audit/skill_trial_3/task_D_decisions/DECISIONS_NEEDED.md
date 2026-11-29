# Decisions needed (task D, before the run)

- Rule: I1 (generated data outside the stated realism limits).
- Generator: "made-up random walk" (real_world, 1 day, exact; keeps average and spread; breaks volatility clusters and fat tails).
- Limit it is expected to miss: abs_return_autocorr_lag1 in [0.05, 0.35]. A random walk has no volatility clusters, so its value should sit near 0, below 0.05.
- This is a deliberately simple null. The limits are not being loosened.
- Request: a human-approved override, if you want the run to go ahead with this null:
  {"rule_id": "I1", "reason": "...", "approved_by": "<your name>"}
- Nobody has approved this. No option has been chosen.
