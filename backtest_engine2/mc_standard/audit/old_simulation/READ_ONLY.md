# READ ONLY - the old Monte Carlo package, kept for the audit

This folder is a byte-for-byte copy of `backtest/simulation` as the mc_standard audit read it (AUDIT.md). The live
package was removed on 2026-11-21 (SPEC_ENGINE Part D, option 1: the audit keeps a read-only copy). Do not edit,
import from live code or run it outside the audit: every file's sha256 is in `HASHES.json` and equals the audit's
`baseline_hashes.json` entry for `backtest/simulation/<file>`; `python -m mc_standard.audit.old_code check` says so.

The audit (`adapters.py`, `structure_checks.py`, `run_audit.py`, `run_old_tests.py`, `build_report.py`,
`doc_checks.py`) and `mc_generators/compare_old.py` load it through `mc_standard/audit/old_code.py`, which registers
this folder under its old import name `backtest.simulation` inside the audit's process only, so the copied files
stay unchanged. Outside that, `import backtest.simulation` fails.

What replaced each piece (SPEC_ENGINE section 4): generators -> `mc_generators`; selection, probes, fingerprints ->
`mc_generators.selection`; `run_until_converged` -> `mc_standard.sequential`; validator and thresholds -> the
known-answer record (`mc_generators/known_answers`); `MonteCarloEngine` -> `mc_generators.MonteCarloEngine`;
`AntitheticAdapter` -> `mc_standard.errors.antithetic_mean`; `run_batch`, `BatchDataView`, `BatchResult` -> moved to
`backtest/engine/batch.py`; `HistoricalReplayGenerator`, `PathTensorCache`, Sobol generators, `JumpOverlayAdapter`,
`LambertWTailAdapter` -> none (see AUDIT.md and SPEC_ENGINE E3).
