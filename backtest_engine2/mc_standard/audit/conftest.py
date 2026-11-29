"""The read-only copy of the removed backtest/simulation keeps its own tests; they run only through
run_old_tests.py (as the audit ran them), never in mc_standard's suite."""
collect_ignore = ["old_simulation"]
