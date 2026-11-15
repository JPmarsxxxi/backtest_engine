# Known-answer record

Built by `python -m mc_generators.known_answers.build_record` from saved results in `known_answers/results/`. Made-up data only. Every number carries its Monte Carlo error.

Code hashes of the results: `2a54bd1baac9518aa05beddb430b262e5768d6a687be928b6b3c6ca332a32f74`, `68d5f4ae4c112054d63ffb5efedcb81911f26642d1b8949754e403b6680d4a7c`, `889c91d2370be9405bdb1ca3ff515365b2895b60f11d175ece513017f775ce89`, `de616d2edbdf3574e11c4b4dc5971d55d74ded85389dcbede6d3aed2b99cff59`, `f872cf49d4f027f09402a3aa472ee38234d5cf1ce9c5240d536661d49e084a70`. Tasks: 136.

The luck-test battery (SPEC 5.3 item 4) is in `COMPARISON.md`, beside the old generators. Step error (item 6): every generator here is exact on its grid, so none needs it.

## Keeps and breaks (SPEC 5.3 item 3, acceptance 4)

Each claim's measures were run on 20 independent seeds (40 datasets or paths per measure). The share is the seeds on which every measure held, with its exact 99% interval. The rules are written in each result (`keeps_breaks.py`).

| Claim | Card text | Held | Share (99% interval) |
|---|---|---|---|
| `iid_resample:keeps:cross_section` | each date's whole cross-section | 20/20 | 100.0% (79.4% to 100.0%) |
| `iid_resample:keeps:marginal` | each asset's marginal distribution, drift and volatility | 20/20 | 100.0% (79.4% to 100.0%) |
| `iid_resample:breaks:time_order_broken` | all time order: autocorrelation and slow signals | 20/20 | 100.0% (79.4% to 100.0%) |
| `iid_resample:breaks:clustering_broken` | volatility clustering | 20/20 | 100.0% (79.4% to 100.0%) |
| `permutation:keeps:cross_section` | each date's whole cross-section | 20/20 | 100.0% (79.4% to 100.0%) |
| `permutation:keeps:exact_values` | the exact set of observed rows (dates shuffled without replacement) | 20/20 | 100.0% (79.4% to 100.0%) |
| `permutation:breaks:time_order_broken` | time order: autocorrelation and slow signals | 20/20 | 100.0% (79.4% to 100.0%) |
| `permutation:breaks:clustering_broken` | volatility clustering | 20/20 | 100.0% (79.4% to 100.0%) |
| `block_bootstrap:keeps:cross_section` | each date's whole cross-section | 20/20 | 100.0% (79.4% to 100.0%) |
| `block_bootstrap:keeps:within_block_dependence` | dependence within blocks, at lags well below the block length | 20/20 | 100.0% (79.4% to 100.0%) |
| `block_bootstrap:breaks:across_block_dependence_broken` | dependence across block joins, at lags beyond the block length | 20/20 | 100.0% (79.4% to 100.0%) |
| `gbm:keeps:mean_cov` | the mean, variance and correlation of log returns | 20/20 | 100.0% (79.4% to 100.0%) |
| `gbm:breaks:fat_tails_broken` | fat tails | 20/20 | 100.0% (79.4% to 100.0%) |
| `gbm:breaks:clustering_broken` | volatility clustering | 20/20 | 100.0% (79.4% to 100.0%) |
| `gbm:breaks:skew_broken` | asymmetry (skew) | 20/20 | 100.0% (79.4% to 100.0%) |
| `gbm:breaks:drift_uncertainty` | any certainty about the drift: the data barely pin it down (P11) | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:keeps:mean_cov` | the mean and covariance | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:keeps:heavy_tails` | heavy tails | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:keeps:tail_dependence` | tail dependence between assets | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:breaks:clustering_broken` | volatility clustering (days are i.i.d.) | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:breaks:one_tail_index` | different tail weights per asset: one tail index for all | 20/20 | 100.0% (79.4% to 100.0%) |
| `student_t:breaks:skew_broken` | asymmetry (skew) | 20/20 | 100.0% (79.4% to 100.0%) |
| `merton_jump:keeps:jump_counts_poisson` | jumps: a Poisson number per step | 20/20 | 100.0% (79.4% to 100.0%) |
| `merton_jump:keeps:heavy_tails` | heavy tails | 12/20 | 60.0% (29.9% to 85.4%) |
| `merton_jump:keeps:skew_kept` | skew with the sign of the mean jump | 20/20 | 100.0% (79.4% to 100.0%) |
| `merton_jump:breaks:clustering_broken` | volatility clustering | 20/20 | 100.0% (79.4% to 100.0%) |
| `merton_jump:breaks:jump_rate_spread` | any certainty about the jump rate: it is poorly pinned down (P12) | 20/20 | 100.0% (79.4% to 100.0%) |
| `garch:keeps:clustering_kept` | volatility clustering | 20/20 | 100.0% (79.4% to 100.0%) |
| `garch:keeps:conditional_tails` | fat conditional tails, from the stated innovation law | 18/20 | 90.0% (61.3% to 99.5%) |
| `garch:keeps:asymmetry_kept` | asymmetry: shocks of one sign raise later volatility more | 20/20 | 100.0% (79.4% to 100.0%) |
| `garch:keeps:same_date_shocks_kept` | same-date dependence between assets' shocks (whole residual rows are redrawn) | 20/20 | 100.0% (79.4% to 100.0%) |
| `garch:breaks:cross_asset_broken` | links between assets (each asset is its own model) | 20/20 | 100.0% (79.4% to 100.0%) |
| `garch:breaks:persistence_bias` | some persistence: fits are biased slightly below the data's (V9) | 20/20 | 100.0% (79.4% to 100.0%) |
| `dcc:keeps:clustering_kept` | volatility clustering per asset | 20/20 | 100.0% (79.4% to 100.0%) |
| `dcc:keeps:time_varying_correlation` | time-varying correlation | 20/20 | 100.0% (79.4% to 100.0%) |
| `dcc:breaks:correlation_break_missed` | structural breaks in correlation, and anything else outside the model | 20/20 | 100.0% (79.4% to 100.0%) |
| `regime_switch:keeps:regime_persistence` | regime persistence: calm and wild periods that last | 20/20 | 100.0% (79.4% to 100.0%) |
| `regime_switch:keeps:heavy_tails` | fat tails from mixing regimes | 20/20 | 100.0% (79.4% to 100.0%) |
| `regime_switch:breaks:within_regime_clustering_broken` | volatility clustering inside a regime | 20/20 | 100.0% (79.4% to 100.0%) |
| `regime_switch:breaks:exponential_acf_decay` | slow decay of absolute-return autocorrelation: it decays exponentially | 19/20 | 95.0% (68.3% to 100.0%) |
| `regime_switch:breaks:geometric_sojourns` | any memory in how long a regime lasts: stays are geometric | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_date_blocks:keeps:same_date_links` | same-date links between stocks | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_date_blocks:keeps:within_block_dependence` | time structure inside a block | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_date_blocks:breaks:across_block_dependence_broken` | links across block joins | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_stock_resample:keeps:stock_history` | each stock's own history | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_stock_resample:breaks:same_date_links_broken` | stocks' shared exposure to dates; bands may be too narrow (H3) | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_two_way:keeps:two_way_effects` | clustering by stock and by date, under Menzel's additive model | 20/20 | 100.0% (79.4% to 100.0%) |
| `panel_two_way:breaks:time_order_broken` | time order: dates are treated as exchangeable (K4) | 20/20 | 100.0% (79.4% to 100.0%) |

## Law checks (SPEC 5.3 item 1, acceptance 6 and 9)

Stated models simulated 1,900 times. A mean passes when the closed form lies inside its 99% interval; a KS rejection rate goes through mc_standard's gate against 5%.

| Check | Closed form | Estimate (99% interval) | Result |
|---|---|---|---|
| dcc: R_t positive definite on every simulated step (|rho| < 1) | - | 1 | holds |
| dcc: stationarity identity of eq. 23, E[Q] = ((1-a-b) S + a E[R]) / (1-b) | 0 | 0.0001267 (-0.0004706 to 0.0007241) | holds |
| dcc: long-run mean of Q_t minus S (reported: equals 0 only if E[R_t] = S, which it is not exactly; SPEC 5.3's 'matches Qbar after rescaling' holds only approximately) | - | -0.003034 (-0.003987 to -0.00208) | reported |
| dcc: time-average of R_t's correlation minus S's (reported: R_t is Q_t rescaled, so its mean equals S only approximately) | - | -0.006321 (-0.007089 to -0.005553) | reported |
| garch: unconditional variance omega/(1-alpha-beta) (Theorem 1) | 0.6667 | 0.6661 (0.6644 to 0.6679) | holds |
| garch: fourth moment, Bollerslev Theorem 2 closed form (condition 0.510 < 1) | 1.388 | 1.385 (1.376 to 1.394) | holds |
| gbm: mean log return per step | 0.0001935 | 0.0001895 (0.0001303 to 0.0002487) | holds |
| gbm: variance of log returns per step | 0.000248 | 0.0002468 (0.0002455 to 0.000248) | holds |
| gbm: normality of standardized log returns (KS) | - | 0.04368 (0.0325 to 0.05722) | holds |
| gbm: mean growth E[S_T/S_0] = exp(mu T) (P4) | 1.083 | 1.083 (1.066 to 1.099) | holds |
| gbm: median growth = exp((mu - sigma^2/2) T) (P4) | 1.05 | 1.054 (1.032 to 1.079) | holds |
| merton: one-step law is Press's Poisson mixture of normals (KS, eq. II.7) | - | 0.05 (0.038 to 0.06431) | holds |
| merton: E[S_{t+1}/S_t] = exp(alpha) with the compensated drift (eq. 2-3) | 1.001 | 1.001 (1.001 to 1.001) | holds |
| merton: mean log return = m + lambda theta (Press II.5) | -0.003 | -0.003005 (-0.003043 to -0.002967) | holds |
| regime: first state drawn from the stationary distribution (Hamilton 4.1) | - | 0.2742 (0.2482 to 0.3014) | holds |
| regime: share of time in state 1 = pi_1 | 0.2857 | 0.2869 (0.2837 to 0.2901) | holds |
| student_t: margins follow t(nu) with the stated scale, so the tail index is nu (KS) | - | 0.05158 (0.03938 to 0.06608) | holds |
| student_t: variance equals the stated covariance | 0.0001 | 9.988e-05 (9.917e-05 to 0.0001006) | holds |

## Recovery (SPEC 5.3 item 2, acceptance 7 and 9b)

1,900 fits per cell. Reported, not gated (SPEC section 9, answer 6). Coverage is of the fit's robust 95% interval; refused share is of all attempted fits.

### dcc

Design: Engle (2002) sec. 5: h1 = .01 + .05 r^2 + .94 h, h2 = .5 + .2 r^2 + .5 h, 1,000 rows; ramp clipped at 0.999
Note: DCC is wrong by construction on Engle's paths, so they measure tracking error, not recovery (M1); the dcc_truth rows draw from DCC itself and score the two-step errors' coverage (9b)

- **dcc_truth/n=250**: a_bias 0.004548 (0.001649 to 0.007447); b_bias -0.04612 (-0.05347 to -0.03877); a_two_step_se_coverage_95 0.9061 (0.8839 to 0.9254); b_two_step_se_coverage_95 0.9127 (0.8912 to 0.9313); asset0_alpha_robust_se_coverage_95 0.9567 (0.9405 to 0.9697); asset0_beta_robust_se_coverage_95 0.9076 (0.8855 to 0.9267); asset1_alpha_robust_se_coverage_95 0.8789 (0.8545 to 0.9007); asset1_beta_robust_se_coverage_95 0.8129 (0.7843 to 0.8394); refused 537; refused_share 0.2826 (0.2563 to 0.31); refusals by reason {'constraint': 537}
- **dcc_truth/n=1000**: a_bias 0.001844 (0.0007268 to 0.002962); b_bias -0.006927 (-0.008697 to -0.005156); a_two_step_se_coverage_95 0.9386 (0.9229 to 0.9519); b_two_step_se_coverage_95 0.947 (0.9323 to 0.9594); asset0_alpha_robust_se_coverage_95 0.9179 (0.9003 to 0.9334); asset0_beta_robust_se_coverage_95 0.9439 (0.9288 to 0.9566); asset1_alpha_robust_se_coverage_95 0.9391 (0.9235 to 0.9524); asset1_beta_robust_se_coverage_95 0.9031 (0.8842 to 0.9198); refused 12; refused_share 0.006316 (0.002606 to 0.01267); refusals by reason {'constraint': 12}
- **dcc_truth/n=2500**: a_bias 0.001611 (0.0009036 to 0.002318); b_bias -0.002462 (-0.003498 to -0.001425); a_two_step_se_coverage_95 0.9342 (0.9182 to 0.948); b_two_step_se_coverage_95 0.94 (0.9246 to 0.9532); asset0_alpha_robust_se_coverage_95 0.9295 (0.913 to 0.9438); asset0_beta_robust_se_coverage_95 0.9405 (0.9251 to 0.9536); asset1_alpha_robust_se_coverage_95 0.9447 (0.9298 to 0.9574); asset1_beta_robust_se_coverage_95 0.9363 (0.9205 to 0.9499); refused 0; refused_share 0 (0 to 0.002421)
- **dcc_truth_t5/n=250**: a_bias 0.01502 (0.0107 to 0.01934); b_bias -0.06571 (-0.07551 to -0.05592); a_two_step_se_coverage_95 0.8776 (0.8513 to 0.9008); b_two_step_se_coverage_95 0.8568 (0.8289 to 0.8818); asset0_alpha_robust_se_coverage_95 0.9625 (0.9461 to 0.9752); asset0_beta_robust_se_coverage_95 0.8535 (0.8253 to 0.8787); asset1_alpha_robust_se_coverage_95 0.816 (0.7855 to 0.8439); asset1_beta_robust_se_coverage_95 0.7127 (0.6779 to 0.7459); nu_bias 1.052 (0.9072 to 1.197); nu_two_step_se_coverage_95 0.9742 (0.96 to 0.9845); refused 699; refused_share 0.3679 (0.3395 to 0.397); refusals by reason {'constraint': 677, 'not_identified': 21, 'no_convergence': 1}
- **dcc_truth_t5/n=2500**: a_bias 0.002085 (0.001036 to 0.003134); b_bias -0.003685 (-0.005287 to -0.002083); a_two_step_se_coverage_95 0.9253 (0.9083 to 0.9401); b_two_step_se_coverage_95 0.9248 (0.9077 to 0.9397); asset0_alpha_robust_se_coverage_95 0.9328 (0.9165 to 0.9468); asset0_beta_robust_se_coverage_95 0.9355 (0.9194 to 0.9492); asset1_alpha_robust_se_coverage_95 0.9141 (0.8961 to 0.93); asset1_beta_robust_se_coverage_95 0.8992 (0.88 to 0.9163); nu_bias 0.06369 (0.04055 to 0.08683); nu_two_step_se_coverage_95 0.9376 (0.9218 to 0.9511); refused 25; refused_share 0.01316 (0.007385 to 0.02149); refusals by reason {'constraint': 25}
- **constant**: mean_abs_correlation_error 0.006991 (0.006668 to 0.007315); a_median 0.01374; b_median 0.8119; refused 1099; refused_share 0.5784 (0.5488 to 0.6076); refusals by reason {'constraint': 1099}
- **sine**: mean_abs_correlation_error 0.1385 (0.1379 to 0.1392); a_median 0.08542; b_median 0.8978; refused 15; refused_share 0.007895 (0.003635 to 0.01477); refusals by reason {'constraint': 15}
- **fast_sine**: mean_abs_correlation_error 0.2262 (0.2258 to 0.2265); a_median 0.1401; b_median 0.4591; refused 19; refused_share 0.01 (0.005087 to 0.0175); refusals by reason {'constraint': 19}
- **step**: mean_abs_correlation_error 0.07175 (0.07123 to 0.07226); a_median 0.0392; b_median 0.9584; refused 13; refused_share 0.006842 (0.002942 to 0.01338); refusals by reason {'constraint': 13}
- **ramp**: mean_abs_correlation_error 0.1555 (0.1548 to 0.1562); a_median 0.09113; b_median 0.8829; refused 17; refused_share 0.008947 (0.004351 to 0.01615); refusals by reason {'constraint': 17}

### garch

Note: Gaussian QML with robust SEs; refusals include fits breaking alpha + beta < 1 or on a bound

- **t5_t_innovation/n=250**: nu_bias 2.49 (1.897 to 3.082); nu_two_step_se_coverage_95 0.9605 (0.9466 to 0.9717); refused 229; refused_share 0.1205 (0.102 to 0.141); refusals by reason {'constraint': 218, 'not_identified': 11}
- **t5_t_innovation/n=2500**: nu_bias 0.1204 (0.0892 to 0.1516); nu_two_step_se_coverage_95 0.9546 (0.9409 to 0.9661); refused 4; refused_share 0.002105 (0.000354 to 0.006613); refusals by reason {'constraint': 4}
- **normal/n=250**: alpha_bias 0.008944 (0.005633 to 0.01225); beta_bias -0.06665 (-0.07541 to -0.0579); persistence_bias -0.05771 (-0.06494 to -0.05047); alpha_robust_se_coverage_95 0.9126 (0.8941 to 0.929); beta_robust_se_coverage_95 0.8698 (0.8481 to 0.8895); refused 103; refused_share 0.05421 (0.0417 to 0.06901); refusals by reason {'constraint': 103}
- **normal/n=2500**: alpha_bias 0.0006146 (-0.0003072 to 0.001536); beta_bias -0.004561 (-0.006053 to -0.00307); persistence_bias -0.003947 (-0.00487 to -0.003024); alpha_robust_se_coverage_95 0.9474 (0.9327 to 0.9597); beta_robust_se_coverage_95 0.9416 (0.9263 to 0.9546); refused 0; refused_share 0 (0 to 0.002421)
- **t5/n=250**: alpha_bias 0.01404 (0.009175 to 0.01891); beta_bias -0.08668 (-0.09745 to -0.07591); persistence_bias -0.07264 (-0.0809 to -0.06438); alpha_robust_se_coverage_95 0.8846 (0.863 to 0.9039); beta_robust_se_coverage_95 0.8242 (0.799 to 0.8475); refused 228; refused_share 0.12 (0.1015 to 0.1404); refusals by reason {'constraint': 228}
- **t5/n=2500**: alpha_bias 0.001868 (0.0003459 to 0.00339); beta_bias -0.007586 (-0.009782 to -0.005391); persistence_bias -0.005718 (-0.007109 to -0.004328); alpha_robust_se_coverage_95 0.9215 (0.9042 to 0.9366); beta_robust_se_coverage_95 0.9346 (0.9186 to 0.9484); refused 3; refused_share 0.001579 (0.0001779 to 0.005766); refusals by reason {'constraint': 3}
- **near_integrated_0.98/n=250**: alpha_bias 0.008562 (0.005607 to 0.01152); beta_bias -0.06218 (-0.06973 to -0.05463); persistence_bias -0.05362 (-0.05969 to -0.04754); alpha_robust_se_coverage_95 0.9112 (0.8923 to 0.9279); beta_robust_se_coverage_95 0.8975 (0.8774 to 0.9154); refused 154; refused_share 0.08105 (0.06573 to 0.09852); refusals by reason {'constraint': 154}
- **near_integrated_0.98/n=2500**: alpha_bias 0.0001698 (-0.0005078 to 0.0008474); beta_bias -0.002923 (-0.00382 to -0.002027); persistence_bias -0.002754 (-0.003255 to -0.002252); alpha_robust_se_coverage_95 0.9395 (0.924 to 0.9527); beta_robust_se_coverage_95 0.9542 (0.9404 to 0.9657); refused 0; refused_share 0 (0 to 0.002421)
- **near_integrated_0.99/n=250**: alpha_bias 0.009091 (0.006635 to 0.01155); beta_bias -0.0775 (-0.08592 to -0.06909); persistence_bias -0.06841 (-0.07557 to -0.06126); alpha_robust_se_coverage_95 0.9682 (0.9548 to 0.9786); beta_robust_se_coverage_95 0.9201 (0.9007 to 0.9369); refused 360; refused_share 0.1895 (0.1669 to 0.2137); refusals by reason {'constraint': 360}
- **near_integrated_0.99/n=2500**: alpha_bias -5.698e-05 (-0.0005656 to 0.0004516); beta_bias -0.002555 (-0.003231 to -0.001879); persistence_bias -0.002612 (-0.002973 to -0.002251); alpha_robust_se_coverage_95 0.9358 (0.9199 to 0.9494); beta_robust_se_coverage_95 0.9447 (0.9298 to 0.9574); refused 0; refused_share 0 (0 to 0.002421)

### gbm

Truth: {'drift': 0.0003, 'sd': 0.01}

- **n=250**: drift_bias 5.163e-06 (-3.283e-05 to 4.316e-05); drift_se_coverage_95 0.9484 (0.9339 to 0.9606); variance_bias 3.609e-08 (-5.028e-07 to 5.749e-07); se_over_drift 2.106 (2.101 to 2.112); refused 0; refused_share 0 (0 to 0.002421)
- **n=2500**: drift_bias -1.105e-05 (-2.265e-05 to 5.492e-07); drift_se_coverage_95 0.9495 (0.9351 to 0.9615); variance_bias -8.366e-08 (-2.482e-07 to 8.088e-08); se_over_drift 0.6663 (0.6658 to 0.6669); refused 0; refused_share 0 (0 to 0.002421)

### merton_jump

Note: refusals are negative variances or no admissible root; Press zeroed them, this build refuses

- **monthly_360**: lambda_bias 0.0585 (0.02213 to 0.09486); lambda_range_10_90 [0.13935855896543373, 1.105464056868677]; theta_bias -0.0121 (-0.01375 to -0.01045); lambda_se_coverage_95 0.8322 (0.8041 to 0.8579); refused 583; refused_share 0.3068 (0.2798 to 0.3348); refusals by reason {'negative_variance': 583}
- **daily_2500**: lambda_bias 0.003278 (0.001128 to 0.005428); lambda_range_10_90 [0.015811300753759625, 0.09919260914596326]; theta_bias -0.00671 (-0.007631 to -0.00579); lambda_se_coverage_95 0.8564 (0.8341 to 0.8769); refused 68; refused_share 0.03579 (0.02572 to 0.04825); refusals by reason {'negative_variance': 68}

### regime_switch

Truth: regime-switch sim.markov_switching_gaussian benchmark (mu .0006/-.0008, sd .007/.018, stay .996/.985)

- **n=250**: state_accuracy 0.7083 (0.6821 to 0.7345); stay0_error -0.2549 (-0.2803 to -0.2295); stay1_error -0.129 (-0.1448 to -0.1132); mu0_error -0.0004054 (-0.0007823 to -2.844e-05); mu1_error 0.0004752 (0.0002401 to 0.0007104); sd0_error -0.0009483 (-0.001079 to -0.0008179); sd1_error -0.004395 (-0.004796 to -0.003994); mu0_robust_se_coverage_95 0.7273 (0.6932 to 0.7596); var0_robust_se_coverage_95 0.7133 (0.6788 to 0.7462); leave0_robust_se_coverage_95 0.7821 (0.7502 to 0.8118); mu1_robust_se_coverage_95 0.8124 (0.7821 to 0.8404); var1_robust_se_coverage_95 0.5979 (0.561 to 0.634); leave1_robust_se_coverage_95 0.9115 (0.8886 to 0.9312); refused 590; refused_share 0.3105 (0.2834 to 0.3386); refusals by reason {'constraint': 579, 'no_convergence': 11}
- **n=2500**: state_accuracy 0.9873 (0.9869 to 0.9876); stay0_error -0.0001374 (-0.0002293 to -4.542e-05); stay1_error -0.002324 (-0.002844 to -0.001803); mu0_error 1.035e-05 (9.579e-07 to 1.974e-05); mu1_error 1.962e-05 (-3.267e-05 to 7.192e-05); sd0_error -7.709e-07 (-7.546e-06 to 6.005e-06); sd1_error -3.774e-05 (-7.68e-05 to 1.317e-06); mu0_robust_se_coverage_95 0.9463 (0.9316 to 0.9588); var0_robust_se_coverage_95 0.9505 (0.9363 to 0.9625); leave0_robust_se_coverage_95 0.9284 (0.9118 to 0.9428); mu1_robust_se_coverage_95 0.9495 (0.9351 to 0.9615); var1_robust_se_coverage_95 0.9416 (0.9263 to 0.9546); leave1_robust_se_coverage_95 0.9421 (0.9269 to 0.955); refused 0; refused_share 0 (0 to 0.002421)

### student_t

Truth: {'nu': 5.0, 'mu': 0.0, 'scale': 0.01}
Note: refusals include nu at the grid's top (not identified) and nu at the 2.02 limit (nu <= 2, M4)

- **n=250**: nu_bias 1.567 (0.9774 to 2.156); nu_median 5.193; mu_se_coverage_95 0.9481 (0.9335 to 0.9604); more_than_one_profile_maximum 0 (0 to 0.002436); psi_se_coverage_95 0.9412 (0.9258 to 0.9543); nu_se_coverage_95 0.9364 (0.9206 to 0.9501); refused 12; refused_share 0.006316 (0.002606 to 0.01267); refusals by reason {'not_identified': 12}
- **n=2500**: nu_bias 0.08161 (0.05118 to 0.112); nu_median 5.013; mu_se_coverage_95 0.9558 (0.9422 to 0.967); more_than_one_profile_maximum 0 (0 to 0.002421); psi_se_coverage_95 0.9495 (0.9351 to 0.9615); nu_se_coverage_95 0.9563 (0.9428 to 0.9675); refused 0; refused_share 0 (0 to 0.002421)

## Burn-in doubling (SPEC 5.3 item 5, acceptance 9c)

### dcc (Engle sine design, 2,000 rows)

- **burn_in=100**: flagged False. mean_squared_return: change 0.004843 (-0.007797 to 0.01748); max_drawdown: change 0.2554 (-0.2836 to 0.7943).
  - Card known_bias ends: "...7.3-7.4); tail dependence beyond the innovation law is not modelled. Burn-in doubling check (1900 paths of 250 rows): no change beyond Monte Carlo error at 99%."
- **burn_in=1000**: flagged False. mean_squared_return: change -0.0162 (-0.04286 to 0.01046); max_drawdown: change -0.1039 (-0.8901 to 0.6822).
  - Card known_bias ends: "...7.3-7.4); tail dependence beyond the innovation law is not modelled. Burn-in doubling check (1900 paths of 250 rows): no change beyond Monte Carlo error at 99%."

### garch (made-up GARCH (persistence 0.99))

- **burn_in=100**: flagged False. mean_squared_return: change -5.324e-07 (-1.639e-06 to 5.743e-07); max_drawdown: change -0.001076 (-0.00606 to 0.003908).
  - Card known_bias ends: "...eters fixed at one fit (their estimation error is not in the paths). Burn-in doubling check (1900 paths of 250 rows): no change beyond Monte Carlo error at 99%."
- **burn_in=1000**: flagged False. mean_squared_return: change 1.095e-07 (-1.937e-06 to 2.156e-06); max_drawdown: change -0.002811 (-0.01063 to 0.005003).
  - Card known_bias ends: "...eters fixed at one fit (their estimation error is not in the paths). Burn-in doubling check (1900 paths of 250 rows): no change beyond Monte Carlo error at 99%."

## Linked assets investigation (SPEC 5.3 item 7, acceptance 11)

1900 datasets per row, 99 draws per test. Share of the no-edge statistic's variance carried by the per-asset drift term D: 98.6% (correlation 0.986). Cause and reading: `BUILD_LOG.md`.

| Null | False alarms | Power | Slope of null centre on D |
|---|---|---|---|
| gbm_fitted_means | 0.0% (0.0% to 0.2%) | 5.1% (3.8% to 6.5%) | 1.001 |
| gbm_zero_means | 4.8% (3.6% to 6.2%) | 45.6% (42.6% to 48.6%) | 0.00263 |
| gbm_zero_means_independent | 33.9% (31.2% to 36.8%) | 87.6% (85.5% to 89.5%) | -0.0004209 |
| iid_resample | 0.0% (0.0% to 0.2%) | 4.9% (3.8% to 6.4%) | 1.003 |
| permutation | 5.2% (3.9% to 6.6%) | 100.0% (99.8% to 100.0%) | 1 |

