"""Shared checks that enforce STANDARD.md. Imports only the standard library, numpy and scipy.

Start with SKILL.md. The known-answer suite (`known_answers`) and the old-code audit (`audit`)
are not imported here, so importing this package runs nothing and touches no old code.
"""
from .blocks import block_length_from_autocovariances, chunk_comparison, suggest_block_length
from .check_results import CheckOutcome, check_results
from .decisions import save_stopped_run, write_decisions_needed
from .errors import (Estimate, antithetic_mean, bias_error, empirical_se_error, exact_two_sided,
                     mc_pvalue, mc_pvalue_se, mc_test_decision, mean_error, moment_matched_mean,
                     quantile_indices, quantile_interval, rate_interval, runs_for_mean, runs_for_rate)
from .failures import CheckFailure, RepetitionFailed, guarded_ratio
from .gate import GateResult, certify, gate_rate
from .generator_card import GeneratorCard
from .plan import Override, RunGuard, RunPlan, check_sealed, load_frozen_spec
from .provenance import code_hash
from .realism import (RealismStat, abs_return_autocorr, at_time_scale, check_realism,
                      gain_loss_asymmetry, kurtosis_stat, squared_return_autocorr, tail_index)
from .results import PRICE_FREE_LINE, STABILITY_WORDING, Report, conditional_reading, render_text
from .sequential import (CAP_REACHED, STOPPED_AT_H, sequential_expected_draws, sequential_pvalue,
                         sequential_support)
from .rng import (check_routine_keeps_stream, final_estimate, pilot_then_fixed, replay,
                  replay_key, run_repetitions, stream)

__all__ = [
    "CAP_REACHED", "CheckFailure", "STOPPED_AT_H", "CheckOutcome", "Estimate", "GateResult", "GeneratorCard", "Override",
    "PRICE_FREE_LINE", "RealismStat", "RepetitionFailed", "Report", "RunGuard", "RunPlan",
    "STABILITY_WORDING", "abs_return_autocorr", "antithetic_mean", "at_time_scale", "bias_error",
    "block_length_from_autocovariances", "certify", "check_realism", "check_results",
    "check_routine_keeps_stream", "check_sealed", "chunk_comparison", "code_hash",
    "conditional_reading", "empirical_se_error", "exact_two_sided", "final_estimate",
    "gain_loss_asymmetry", "gate_rate", "guarded_ratio", "kurtosis_stat", "load_frozen_spec",
    "mc_pvalue", "mc_pvalue_se", "mc_test_decision", "mean_error", "moment_matched_mean",
    "pilot_then_fixed", "quantile_indices", "quantile_interval", "rate_interval", "render_text",
    "replay", "replay_key", "run_repetitions", "runs_for_mean", "runs_for_rate",
    "save_stopped_run", "sequential_expected_draws", "sequential_pvalue", "sequential_support",
    "squared_return_autocorr", "stream", "suggest_block_length", "tail_index",
    "write_decisions_needed",
]
