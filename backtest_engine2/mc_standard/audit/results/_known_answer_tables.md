Tasks: 224. Seed: 20261109. Code hash: `6c13a0267572360f2b88c0da72a4012fdedab514b53923aa4941d9b6710f600f` (224 tasks).

Each cell: outcome, rate, exact 99% interval. False alarms are judged against 5% and coverage against 95%. Power has no pass mark and is reported only.

#### Old generators as a luck test's null, on price paths: false alarms with no true edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `AntitheticAdapter` | pass 5.2% (3.9-6.6) | pass 4.8% (3.6-6.2) | fail 41.2% (38.2-44.1) | pass 4.7% (3.6-6.1) | too_cautious 1.3% (0.7-2.1) |
| `BlockBootstrapGenerator` | pass 5.0% (3.8-6.4) | pass 4.9% (3.8-6.4) | pass 5.9% (4.6-7.4) | pass 4.9% (3.7-6.3) | too_cautious 0.0% (0.0-0.3) |
| `GarchGenerator` | pass 4.8% (3.7-6.3) | pass 5.0% (3.8-6.4) | fail 41.4% (38.5-44.4) | pass 4.8% (3.7-6.3) | fail 36.7% (33.8-39.6) |
| `GaussianGenerator` | pass 5.2% (3.9-6.6) | pass 4.7% (3.6-6.1) | fail 41.2% (38.3-44.2) | pass 5.0% (3.8-6.4) | too_cautious 1.3% (0.7-2.1) |
| `HistoricalReplayGenerator` | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) |
| `JumpOverlayAdapter` | pass 4.3% (3.2-5.7) | pass 4.4% (3.3-5.8) | pass 5.7% (4.4-7.2) | pass 4.2% (3.1-5.5) | too_cautious 0.0% (0.0-0.3) |
| `LambertWTailAdapter` | pass 5.1% (3.9-6.5) | pass 4.7% (3.5-6.1) | fail 41.3% (38.4-44.2) | pass 5.0% (3.8-6.4) | too_cautious 1.3% (0.7-2.1) |
| `MultivariateGenerator` | inconclusive | inconclusive | inconclusive | pass 4.8% (3.7-6.3) | too_cautious 0.0% (0.0-0.3) |
| `PermutationGenerator` | pass 4.9% (3.7-6.3) | pass 5.2% (4.0-6.7) | fail 42.5% (39.5-45.4) | pass 4.5% (3.4-5.9) | pass 4.5% (3.4-5.9) |
| `SobolGaussianGenerator` | pass 4.8% (3.7-6.3) | pass 4.8% (3.7-6.3) | fail 40.9% (38.0-43.9) | pass 4.7% (3.6-6.1) | inconclusive |
| `SobolMultivariateGenerator` | inconclusive | inconclusive | inconclusive | pass 4.6% (3.4-6.0) | inconclusive |

#### Old generators as a luck test's null, on price paths: power with a planted edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `AntitheticAdapter` | reported 95.3% (94.1-96.3) | reported 98.9% (98.3-99.4) | reported 95.3% (94.1-96.3) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `BlockBootstrapGenerator` | reported 95.4% (94.2-96.4) | reported 98.8% (98.1-99.3) | reported 66.7% (64.2-69.1) | reported 81.2% (79.1-83.1) | reported 3.8% (2.8-4.9) |
| `GarchGenerator` | reported 95.2% (94.0-96.3) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.3) | reported 81.3% (79.2-83.2) | reported 89.2% (87.5-90.7) |
| `GaussianGenerator` | reported 95.2% (93.9-96.2) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.2) | reported 81.0% (78.9-82.9) | reported 100.0% (99.8-100.0) |
| `HistoricalReplayGenerator` | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) |
| `JumpOverlayAdapter` | reported 94.4% (93.1-95.5) | reported 98.7% (98.0-99.2) | reported 66.4% (63.9-68.8) | reported 79.3% (77.2-81.4) | reported 3.8% (2.8-4.9) |
| `LambertWTailAdapter` | reported 95.2% (94.0-96.2) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.2) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `MultivariateGenerator` | inconclusive | inconclusive | inconclusive | reported 81.0% (78.9-83.0) | reported 3.3% (2.5-4.4) |
| `PermutationGenerator` | reported 95.0% (93.8-96.1) | reported 98.8% (98.2-99.3) | reported 95.6% (94.5-96.6) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `SobolGaussianGenerator` | reported 95.5% (94.3-96.5) | reported 99.0% (98.4-99.5) | reported 95.3% (94.1-96.3) | reported 81.4% (79.3-83.4) | inconclusive |
| `SobolMultivariateGenerator` | inconclusive | inconclusive | inconclusive | reported 81.2% (79.1-83.2) | inconclusive |

#### signal_eval nulls and tests, on panels: false alarms with no true edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_resampled_null` | pass 5.5% (4.2-7.0) | pass 4.8% (3.6-6.2) | fail 10.6% (8.8-12.5) | pass 4.3% (3.2-5.7) | too_cautious 0.0% (0.0-0.3) |
| `fixed_b_test` | pass 4.6% (3.5-6.0) | pass 4.5% (3.3-5.8) | fail 63.6% (60.7-66.4) | pass 4.9% (3.7-6.3) | pass 5.1% (3.8-6.5) |
| `naive_t_test` | pass 4.9% (3.7-6.3) | pass 4.7% (3.6-6.1) | fail 43.9% (41.0-46.9) | pass 4.7% (3.5-6.1) | pass 4.9% (3.8-6.4) |
| `nw_t_test` | pass 6.2% (4.8-7.7) | pass 5.5% (4.3-7.0) | fail 35.2% (32.4-38.1) | pass 5.1% (3.9-6.5) | pass 6.1% (4.7-7.6) |
| `shuffled_null` | pass 4.8% (3.6-6.2) | pass 4.4% (3.2-5.7) | fail 43.0% (40.1-46.0) | pass 4.6% (3.4-6.0) | fail 33.4% (30.6-36.2) |
| `signflip_test` | pass 4.7% (3.5-6.1) | pass 4.3% (3.2-5.7) | fail 63.8% (60.9-66.7) | pass 4.8% (3.6-6.2) | pass 5.1% (3.8-6.5) |

#### signal_eval nulls and tests, on panels: power with a planted edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_resampled_null` | reported 91.8% (90.3-93.2) | reported 99.9% (99.6-100.0) | reported 82.1% (80.1-84.1) | reported 63.0% (60.5-65.5) | reported 44.0% (41.5-46.6) |
| `fixed_b_test` | reported 85.0% (83.1-86.8) | reported 99.7% (99.3-99.9) | reported 86.8% (85.0-88.5) | reported 48.8% (46.2-51.4) | reported 46.3% (43.7-48.9) |
| `naive_t_test` | reported 92.7% (91.2-94.0) | reported 99.9% (99.6-100.0) | reported 92.4% (90.9-93.7) | reported 64.3% (61.8-66.7) | reported 60.3% (57.7-62.8) |
| `nw_t_test` | reported 93.0% (91.6-94.3) | reported 99.9% (99.6-100.0) | reported 88.0% (86.2-89.6) | reported 66.0% (63.5-68.4) | reported 62.5% (59.9-65.0) |
| `shuffled_null` | reported 92.5% (91.0-93.8) | reported 100.0% (99.7-100.0) | reported 92.0% (90.5-93.3) | reported 63.2% (60.7-65.7) | reported 93.4% (92.0-94.6) |
| `signflip_test` | reported 84.4% (82.4-86.2) | reported 99.6% (99.1-99.9) | reported 87.2% (85.4-88.9) | reported 46.8% (44.3-49.4) | reported 45.6% (43.0-48.2) |

#### Interval coverage, no edge (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_bootstrap_fit_heuristic` | pass 94.5% (93.0-95.8) | fail 93.1% (91.5-94.5) | fail 73.7% (71.1-76.3) | pass 93.9% (92.4-95.3) | pass 94.1% (92.6-95.4) |
| `block_bootstrap_length_12` | fail 93.4% (91.8-94.8) | fail 92.7% (91.0-94.1) | fail 64.4% (61.5-67.2) | fail 91.8% (90.1-93.4) | fail 92.0% (90.3-93.5) |
| `nw_error` | pass 93.9% (92.3-95.2) | fail 93.6% (92.0-95.0) | fail 36.1% (33.2-38.9) | pass 94.7% (93.3-96.0) | fail 93.3% (91.6-94.7) |

#### Interval coverage, planted (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_bootstrap_fit_heuristic` | pass 94.3% (92.7-95.6) | pass 93.7% (92.2-95.1) | fail 71.3% (68.5-73.9) | pass 94.5% (93.0-95.8) | pass 93.8% (92.2-95.1) |
| `block_bootstrap_length_12` | fail 93.0% (91.4-94.4) | fail 92.8% (91.1-94.2) | fail 62.6% (59.7-65.5) | fail 92.7% (91.0-94.1) | fail 91.5% (89.7-93.1) |
| `nw_error` | pass 93.8% (92.2-95.1) | pass 94.3% (92.8-95.6) | fail 36.3% (33.4-39.2) | fail 93.4% (91.8-94.8) | pass 94.6% (93.2-95.9) |

#### Stop rule `power_curve`: coverage of the true value (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `power_curve` | fail 84.1% (81.8-86.2) | fail 1.2% (0.7-2.0) | fail 93.4% (91.8-94.8) | pass 94.9% (93.5-96.2) | pass 94.0% (92.5-95.3) |

- tidy: true_power 0.93, mean_reps 166.6
- fat_tails: true_power 0.9998, mean_reps 50
- slow_signals: true_power 0.872, mean_reps 308.2
- few_assets: true_power 0.6613, mean_reps 586.3
- linked_assets: true_power 0.626, mean_reps 601.3

#### Stop rule `run_until_converged`: coverage of the true value (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `run_until_converged` | pass 94.1% (92.5-95.4) | pass 95.1% (93.6-96.2) | pass 94.2% (92.6-95.5) | pass 94.0% (92.5-95.3) | pass 94.9% (93.5-96.2) |

- tidy: true_mean_sharpe 0.005379, true_mean_sharpe_se 0.003573, mean_paths 253.4, converged_share 1
- fat_tails: true_mean_sharpe -0.003133, true_mean_sharpe_se 0.003549, mean_paths 254.1, converged_share 1
- slow_signals: true_mean_sharpe -0.01598, true_mean_sharpe_se 0.04002, mean_paths 1e+04, converged_share 0
- few_assets: true_mean_sharpe -0.003944, true_mean_sharpe_se 0.005059, mean_paths 457.6, converged_share 1
- linked_assets: true_mean_sharpe -0.005916, true_mean_sharpe_se 0.00502, mean_paths 456.4, converged_share 1

#### Self-tests and validators

| Task | Measure | Result |
|---|---|---|
| `selftest/A1` | power | 92.3% (90.6-93.8), reduced precision |
| `selftest/A1_coverage` | coverage | fail 93.7% (92.2-95.1) |
| `selftest/A2` | power | 91.8% (90.1-93.4), reduced precision |
| `selftest/A3` | power | 100.0% (99.7-100.0), reduced precision |
| `selftest/A4_overlap/a_fresh_signal/nw_two_sided_rate` | false_alarm | fail 6.8% (5.4-8.4) |
| `selftest/A4_overlap/a_fresh_signal/fixed_b_rate` | false_alarm | pass 4.4% (3.3-5.8) |
| `selftest/A4_overlap/a_fresh_signal/signflip_rate` | false_alarm | pass 4.7% (3.5-6.1) |
| `selftest/A4_overlap/a_fresh_signal/nw_rate` | false_alarm | pass 6.2% (4.8-7.7) |
| `selftest/A4_overlap/a_fresh_signal/naive_rate` | false_alarm | pass 5.2% (4.0-6.7) |
| `selftest/A4_overlap/b_persistent_signal/nw_two_sided_rate` | false_alarm | fail 13.6% (11.7-15.8) |
| `selftest/A4_overlap/b_persistent_signal/fixed_b_rate` | false_alarm | fail 9.6% (8.0-11.5) |
| `selftest/A4_overlap/b_persistent_signal/signflip_rate` | false_alarm | fail 8.9% (7.3-10.7) |
| `selftest/A4_overlap/b_persistent_signal/nw_rate` | false_alarm | fail 10.3% (8.6-12.2) |
| `selftest/A4_overlap/b_persistent_signal/naive_rate` | false_alarm | fail 28.7% (26.1-31.5) |
| `selftest/A5` | power | 92.6% (91.0-94.1), reduced precision |
| `selftest/A6` | power | 92.1% (90.3-93.6), reduced precision |
| `selftest/A7` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/fat_tails/correct_generator_passes` | power | 0.1% (0.0-0.4), reduced precision |
| `validator/backtest/fat_tails/gaussian_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/fat_tails/correct_passes/mean_z` | power | 97.5% (96.4-98.3), reduced precision |
| `validator/backtest/fat_tails/correct_passes/std_ratio` | power | 44.6% (41.6-47.6), reduced precision |
| `validator/backtest/fat_tails/correct_passes/skew_diff` | power | 43.1% (40.2-46.1), reduced precision |
| `validator/backtest/fat_tails/correct_passes/kurt_ratio` | power | 36.5% (33.7-39.4), reduced precision |
| `validator/backtest/fat_tails/correct_passes/ks_pvalue` | power | 87.2% (85.1-89.1), reduced precision |
| `validator/backtest/fat_tails/correct_passes/hill_tail_diff` | power | 48.5% (45.6-51.5), reduced precision |
| `validator/backtest/fat_tails/correct_passes/acf_r_lag1_diff` | power | 59.1% (56.1-62.0), reduced precision |
| `validator/backtest/fat_tails/correct_passes/acf_abs_r_lag1_diff` | power | 80.6% (78.2-82.9), reduced precision |
| `validator/backtest/fat_tails/correct_passes/ljung_box_r2_pvalue` | power | 4.3% (3.2-5.7), reduced precision |
| `validator/backtest/fat_tails/correct_passes/corr_frobenius_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/few_assets/correct_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/few_assets/gaussian_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/few_assets/correct_passes/mean_z` | power | 99.3% (98.7-99.7), reduced precision |
| `validator/backtest/few_assets/correct_passes/std_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/few_assets/correct_passes/skew_diff` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/few_assets/correct_passes/kurt_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/few_assets/correct_passes/ks_pvalue` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/few_assets/correct_passes/hill_tail_diff` | power | 48.1% (45.1-51.1), reduced precision |
| `validator/backtest/few_assets/correct_passes/acf_r_lag1_diff` | power | 49.3% (46.3-52.2), reduced precision |
| `validator/backtest/few_assets/correct_passes/acf_abs_r_lag1_diff` | power | 99.5% (98.9-99.8), reduced precision |
| `validator/backtest/few_assets/correct_passes/ljung_box_r2_pvalue` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/few_assets/correct_passes/corr_frobenius_ratio` | power | 80.2% (77.8-82.5), reduced precision |
| `validator/backtest/linked_assets/correct_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/linked_assets/gaussian_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/linked_assets/correct_passes/mean_z` | power | 98.9% (98.2-99.5), reduced precision |
| `validator/backtest/linked_assets/correct_passes/std_ratio` | power | 22.9% (20.5-25.5), reduced precision |
| `validator/backtest/linked_assets/correct_passes/skew_diff` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/linked_assets/correct_passes/kurt_ratio` | power | 93.9% (92.3-95.2), reduced precision |
| `validator/backtest/linked_assets/correct_passes/ks_pvalue` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/linked_assets/correct_passes/hill_tail_diff` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/linked_assets/correct_passes/acf_r_lag1_diff` | power | 50.5% (47.5-53.5), reduced precision |
| `validator/backtest/linked_assets/correct_passes/acf_abs_r_lag1_diff` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/linked_assets/correct_passes/ljung_box_r2_pvalue` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/linked_assets/correct_passes/corr_frobenius_ratio` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/slow_signals/correct_generator_passes` | power | 0.1% (0.0-0.4), reduced precision |
| `validator/backtest/slow_signals/gaussian_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/slow_signals/correct_passes/mean_z` | power | 15.2% (13.2-17.4), reduced precision |
| `validator/backtest/slow_signals/correct_passes/std_ratio` | power | 30.8% (28.1-33.6), reduced precision |
| `validator/backtest/slow_signals/correct_passes/skew_diff` | power | 55.9% (53.0-58.9), reduced precision |
| `validator/backtest/slow_signals/correct_passes/kurt_ratio` | power | 93.5% (91.9-94.9), reduced precision |
| `validator/backtest/slow_signals/correct_passes/ks_pvalue` | power | 2.6% (1.8-3.7), reduced precision |
| `validator/backtest/slow_signals/correct_passes/hill_tail_diff` | power | 9.4% (7.8-11.3), reduced precision |
| `validator/backtest/slow_signals/correct_passes/acf_r_lag1_diff` | power | 99.6% (99.0-99.9), reduced precision |
| `validator/backtest/slow_signals/correct_passes/acf_abs_r_lag1_diff` | power | 99.4% (98.8-99.8), reduced precision |
| `validator/backtest/slow_signals/correct_passes/ljung_box_r2_pvalue` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/slow_signals/correct_passes/corr_frobenius_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/tidy/correct_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/tidy/gaussian_generator_passes` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/tidy/correct_passes/mean_z` | power | 97.2% (96.0-98.0), reduced precision |
| `validator/backtest/tidy/correct_passes/std_ratio` | power | 99.7% (99.2-99.9), reduced precision |
| `validator/backtest/tidy/correct_passes/skew_diff` | power | 99.5% (99.0-99.8), reduced precision |
| `validator/backtest/tidy/correct_passes/kurt_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/backtest/tidy/correct_passes/ks_pvalue` | power | 95.9% (94.6-97.0), reduced precision |
| `validator/backtest/tidy/correct_passes/hill_tail_diff` | power | 35.9% (33.1-38.8), reduced precision |
| `validator/backtest/tidy/correct_passes/acf_r_lag1_diff` | power | 73.6% (70.9-76.2), reduced precision |
| `validator/backtest/tidy/correct_passes/acf_abs_r_lag1_diff` | power | 96.8% (95.7-97.8), reduced precision |
| `validator/backtest/tidy/correct_passes/ljung_box_r2_pvalue` | power | 0.0% (0.0-0.3), reduced precision |
| `validator/backtest/tidy/correct_passes/corr_frobenius_ratio` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/signal_eval/same_maker_trusted` | power | 100.0% (99.7-100.0), reduced precision |
| `validator/signal_eval/wrong_overlap_trusted` | power | 0.0% (0.0-0.3), reduced precision |

#### Inconclusive or reduced-precision results and why

- `generator/MultivariateGenerator/tidy/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/fat_tails/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/slow_signals/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolGaussianGenerator/linked_assets/false_alarm`: 1900 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/SobolMultivariateGenerator/tidy/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/fat_tails/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/slow_signals/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/linked_assets/false_alarm`: 1900 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/MultivariateGenerator/tidy/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/fat_tails/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/slow_signals/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolGaussianGenerator/linked_assets/power`: 2500 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/SobolMultivariateGenerator/tidy/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/fat_tails/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/slow_signals/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/linked_assets/power`: 2500 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `selftest/A1`: reduced precision, n = 1900 is below the power target
- `selftest/A2`: reduced precision, n = 1900 is below the power target
- `selftest/A3`: reduced precision, n = 1900 is below the power target
- `selftest/A5`: reduced precision, n = 1900 is below the power target
- `selftest/A6`: reduced precision, n = 1900 is below the power target
- `selftest/A7`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/gaussian_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/mean_z`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/std_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/skew_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/kurt_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/ks_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/hill_tail_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/acf_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/acf_abs_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/ljung_box_r2_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/fat_tails/correct_passes/corr_frobenius_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/gaussian_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/mean_z`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/std_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/skew_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/kurt_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/ks_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/hill_tail_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/acf_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/acf_abs_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/ljung_box_r2_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/few_assets/correct_passes/corr_frobenius_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/gaussian_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/mean_z`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/std_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/skew_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/kurt_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/ks_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/hill_tail_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/acf_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/acf_abs_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/ljung_box_r2_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/linked_assets/correct_passes/corr_frobenius_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/gaussian_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/mean_z`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/std_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/skew_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/kurt_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/ks_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/hill_tail_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/acf_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/acf_abs_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/ljung_box_r2_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/slow_signals/correct_passes/corr_frobenius_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/gaussian_generator_passes`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/mean_z`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/std_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/skew_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/kurt_ratio`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/ks_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/hill_tail_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/acf_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/acf_abs_r_lag1_diff`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/ljung_box_r2_pvalue`: reduced precision, n = 1900 is below the power target
- `validator/backtest/tidy/correct_passes/corr_frobenius_ratio`: reduced precision, n = 1900 is below the power target
- `validator/signal_eval/same_maker_trusted`: reduced precision, n = 1900 is below the power target
- `validator/signal_eval/wrong_overlap_trusted`: reduced precision, n = 1900 is below the power target

#### Callers of each old public name

| Name | Engine or routine code | Notebooks and examples | Docs | Old tests | Examples (file:line) |
|---|---|---|---|---|---|
| `AdaptiveResult` | 0 | 0 | 4 | 2 | `repo:backtest_engine2/skills/10-simulation.md:30`, `repo:backtest_engine2/skills/10-simulation.md:356`, `repo:backtest_engine2/skills/10-simulation.md:371` |
| `AntitheticAdapter` | 0 | 2 | 2 | 10 | `repo:backtest_engine2/skills/10-simulation.md:128`, `repo:backtest_engine2/skills/10-simulation.md:607`, `repo:examples/_build.py:75` |
| `BatchDataView` | 0 | 0 | 5 | 3 | `repo:MC_DESIGN.md:293`, `repo:backtest_engine2/skills/10-simulation.md:31`, `repo:backtest_engine2/skills/10-simulation.md:382` |
| `BatchResult` | 0 | 0 | 5 | 3 | `repo:backtest_engine2/skills/10-simulation.md:31`, `repo:backtest_engine2/skills/10-simulation.md:382`, `repo:backtest_engine2/skills/10-simulation.md:395` |
| `BlockBootstrapGenerator` | 0 | 38 | 11 | 19 | `repo:MC_DESIGN.md:56`, `repo:backtest_engine2/pmm_strategy.ipynb:4205`, `repo:backtest_engine2/pmm_strategy.ipynb:4224` |
| `DEFAULT_THRESHOLDS` | 0 | 0 | 3 | 4 | `repo:backtest_engine2/skills/10-simulation.md:25`, `repo:backtest_engine2/skills/10-simulation.md:142`, `repo:backtest_engine2/skills/10-simulation.md:497` |
| `FingerprintCache` | 0 | 0 | 9 | 4 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:307`, `repo:backtest_engine2/skills/10-simulation.md:27`, `repo:backtest_engine2/skills/10-simulation.md:227` |
| `GarchGenerator` | 0 | 2 | 3 | 15 | `repo:backtest_engine2/skills/10-simulation.md:92`, `repo:backtest_engine2/skills/10-simulation.md:486`, `repo:backtest_engine2/skills/10-simulation.md:487` |
| `GaussianGenerator` | 0 | 23 | 5 | 62 | `repo:MC_DESIGN.md:55`, `repo:MC_DESIGN.md:252`, `repo:backtest_engine2/pmm_strategy.ipynb:4204` |
| `GeneratorValidator` | 0 | 16 | 14 | 18 | `repo:MC_DESIGN.md:180`, `repo:backtest_engine2/pmm_strategy.ipynb:4207`, `repo:backtest_engine2/pmm_strategy.ipynb:4228` |
| `HistoricalReplayGenerator` | 0 | 3 | 2 | 13 | `repo:backtest_engine2/skills/10-simulation.md:90`, `repo:backtest_engine2/skills/10-simulation.md:607`, `repo:examples/_build.py:73` |
| `JumpOverlayAdapter` | 0 | 2 | 4 | 14 | `repo:backtest_engine2/skills/10-simulation.md:122`, `repo:backtest_engine2/skills/10-simulation.md:126`, `repo:backtest_engine2/skills/10-simulation.md:285` |
| `LambertWTailAdapter` | 0 | 2 | 6 | 14 | `repo:MC_DESIGN.md:65`, `repo:MC_DESIGN.md:220`, `repo:MC_DESIGN.md:227` |
| `MonteCarloEngine` | 0 | 33 | 28 | 19 | `repo:backtest_engine2/pmm_strategy.ipynb:4203`, `repo:backtest_engine2/pmm_strategy.ipynb:4234`, `repo:backtest_engine2/README.md:43` |
| `MonteCarloResult` | 0 | 0 | 11 | 0 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:313`, `repo:backtest_engine2/skills/00-overview.md:115`, `repo:backtest_engine2/skills/10-simulation.md:29` |
| `MultivariateGenerator` | 0 | 2 | 5 | 15 | `repo:MC_DESIGN.md:59`, `repo:MC_DESIGN.md:253`, `repo:backtest_engine2/skills/10-simulation.md:93` |
| `PathGenerator` | 0 | 0 | 13 | 5 | `repo:MC_DESIGN.md:47`, `repo:MC_DESIGN.md:227`, `repo:MC_DESIGN.md:230` |
| `PathTensorCache` | 0 | 6 | 9 | 8 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:311`, `repo:backtest_engine2/skills/00-overview.md:192`, `repo:backtest_engine2/skills/10-simulation.md:32` |
| `PermutationGenerator` | 0 | 26 | 5 | 13 | `repo:MC_DESIGN.md:61`, `repo:backtest_engine2/pmm_strategy.ipynb:4206`, `repo:backtest_engine2/pmm_strategy.ipynb:4225` |
| `Probe` | 0 | 0 | 4 | 1 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:306`, `repo:backtest_engine2/skills/10-simulation.md:26`, `repo:backtest_engine2/skills/10-simulation.md:197` |
| `ProbeBattery` | 0 | 4 | 7 | 15 | `repo:backtest_engine2/README.md:43`, `repo:backtest_engine2/signal_eval/MODULE_WALK.md:306`, `repo:backtest_engine2/skills/10-simulation.md:26` |
| `SobolGaussianGenerator` | 0 | 2 | 3 | 9 | `repo:backtest_engine2/skills/10-simulation.md:88`, `repo:backtest_engine2/skills/10-simulation.md:98`, `repo:backtest_engine2/skills/10-simulation.md:495` |
| `SobolMultivariateGenerator` | 0 | 2 | 3 | 7 | `repo:backtest_engine2/skills/10-simulation.md:94`, `repo:backtest_engine2/skills/10-simulation.md:98`, `repo:backtest_engine2/skills/10-simulation.md:495` |
| `Threshold` | 0 | 0 | 0 | 0 | none |
| `ValidationResult` | 0 | 0 | 3 | 3 | `repo:backtest_engine2/skills/10-simulation.md:148`, `repo:backtest_engine2/skills/10-simulation.md:172`, `repo:backtest_engine2/skills/10-simulation.md:176` |
| `fingerprint` | 0 | 4 | 14 | 12 | `repo:MC_DESIGN.md:32`, `repo:MC_DESIGN.md:73`, `repo:backtest_engine2/README.md:43` |
| `panel_from_returns` | 0 | 11 | 6 | 10 | `repo:backtest_engine2/notebooks/arhmm_oil_faithful/cell8_mc.json:4`, `repo:backtest_engine2/notebooks/arhmm_oil_faithful/run_mc.py:84`, `repo:backtest_engine2/notebooks/arhmm_oil_faithful/run_mc.py:129` |
| `run_batch` | 0 | 6 | 10 | 15 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:310`, `repo:backtest_engine2/skills/02-strategy.md:77`, `repo:backtest_engine2/skills/02-strategy.md:341` |
| `run_until_converged` | 0 | 4 | 6 | 10 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:309`, `repo:backtest_engine2/skills/10-simulation.md:30`, `repo:backtest_engine2/skills/10-simulation.md:356` |
| `select_generators` | 0 | 4 | 10 | 13 | `repo:backtest_engine2/README.md:43`, `repo:backtest_engine2/signal_eval/MODULE_WALK.md:307`, `repo:backtest_engine2/skills/10-simulation.md:28` |
| `signal_eval.simulation.harness` | 0 | 0 | 0 | 1 | none |
| `signal_eval.simulation.makers` | 8 | 0 | 0 | 33 | `routine:lib/score.py:482`, `routine:lib/score.py:500`, `routine:lib/score.py:528` |
| `signal_eval.simulation.power` | 1 | 0 | 1 | 2 | `routine:SPEC.md:46`, `routine:lib/score.py:501` |
| `signal_eval.simulation.selftests` | 1 | 0 | 0 | 1 | `routine:lib/score.py:502` |
| `signal_eval.simulation.validator` | 1 | 0 | 0 | 6 | `routine:lib/score.py:503` |
