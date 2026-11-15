# Old and new generators as a luck test's null

Built by `python -B -m mc_generators.compare_old table` from saved results. Every row ran on the same made-up data (seed 20261109, mc_standard's families and namespaces). False alarms are judged against 5% and power is reported only, each with its exact 99% interval (mc_standard's gate). A result is inconclusive when repetitions failed (for new generators, usually a refused fit) or precision fell short; it is never shown as a pass.

New code hash (mc_generators): `2a54bd1baac9518aa05beddb430b262e5768d6a687be928b6b3c6ca332a32f74`, `de616d2edbdf3574e11c4b4dc5971d55d74ded85389dcbede6d3aed2b99cff59`, `f872cf49d4f027f09402a3aa472ee38234d5cf1ce9c5240d536661d49e084a70`. Old reruns' mc_standard code hash: `236242b93020bc50eabf8ebf710758b38ddf6741ad2248d261504d8dc062d45c`.

## price path: false alarms with no true edge

| Generator | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| old `AntitheticAdapter` | pass 5.2% (3.9%-6.6%) | pass 4.8% (3.6%-6.2%) | fail 41.2% (38.2%-44.1%) | pass 4.7% (3.6%-6.1%) | too_cautious 1.3% (0.7%-2.1%) |
| old `BlockBootstrapGenerator` | pass 5.0% (3.8%-6.4%) | pass 4.9% (3.8%-6.4%) | pass 5.9% (4.6%-7.4%) | pass 4.9% (3.7%-6.3%) | too_cautious 0.0% (0.0%-0.3%) |
| old `GarchGenerator` | pass 4.8% (3.7%-6.3%) | pass 5.0% (3.8%-6.4%) | fail 41.4% (38.5%-44.4%) | pass 4.8% (3.7%-6.3%) | fail 36.7% (33.8%-39.6%) |
| old `GaussianGenerator` | pass 5.2% (3.9%-6.6%) | pass 4.7% (3.6%-6.1%) | fail 41.2% (38.3%-44.2%) | pass 5.0% (3.8%-6.4%) | too_cautious 1.3% (0.7%-2.1%) |
| old `HistoricalReplayGenerator` | too_cautious 0.0% (0.0%-0.3%) | too_cautious 0.0% (0.0%-0.3%) | too_cautious 0.0% (0.0%-0.3%) | too_cautious 0.0% (0.0%-0.3%) | too_cautious 0.0% (0.0%-0.3%) |
| old `JumpOverlayAdapter` | pass 4.3% (3.2%-5.7%) | pass 4.4% (3.3%-5.8%) | pass 5.7% (4.4%-7.2%) | pass 4.2% (3.1%-5.5%) | too_cautious 0.0% (0.0%-0.3%) |
| old `LambertWTailAdapter` | pass 5.1% (3.9%-6.5%) | pass 4.7% (3.5%-6.1%) | fail 41.3% (38.4%-44.2%) | pass 5.0% (3.8%-6.4%) | too_cautious 1.3% (0.7%-2.1%) |
| old `MultivariateGenerator` | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | pass 4.8% (3.7%-6.3%) | too_cautious 0.0% (0.0%-0.3%) |
| old `PermutationGenerator` | pass 4.9% (3.7%-6.3%) | pass 5.2% (4.0%-6.7%) | fail 42.5% (39.5%-45.4%) | pass 4.5% (3.4%-5.9%) | pass 4.5% (3.4%-5.9%) |
| old `SobolGaussianGenerator` | pass 4.8% (3.7%-6.3%) | pass 4.8% (3.7%-6.3%) | fail 40.9% (38.0%-43.9%) | pass 4.7% (3.6%-6.1%) | inconclusive (1900 failed: ValueError: Maximum supported dimensionality is 21201.) |
| old `SobolMultivariateGenerator` | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (1900 failed: ValueError: cov must be (1, 1) to match mu, got ()) | pass 4.6% (3.4%-6.0%) | inconclusive (1900 failed: ValueError: Maximum supported dimensionality is 21201.) |
| **new `iid_resample`** | pass 5.0% (3.8%-6.4%) | pass 5.1% (3.9%-6.5%) | fail 41.1% (38.1%-44.0%) | pass 4.6% (3.5%-6.0%) | too_cautious 0.0% (0.0%-0.3%) |
| **new `permutation`** | pass 4.9% (3.8%-6.4%) | pass 5.1% (3.9%-6.5%) | fail 42.4% (39.4%-45.3%) | pass 4.8% (3.6%-6.2%) | pass 4.4% (3.3%-5.8%) |
| **new `block_bootstrap`** | pass 4.9% (3.8%-6.4%) | pass 4.8% (3.7%-6.3%) | fail 8.5% (6.9%-10.3%) | pass 4.7% (3.6%-6.1%) | too_cautious 0.0% (0.0%-0.3%) |
| **new `gbm`** | pass 4.8% (3.7%-6.3%) | pass 5.0% (3.8%-6.4%) | fail 41.0% (38.1%-44.0%) | pass 4.8% (3.6%-6.2%) | too_cautious 0.0% (0.0%-0.3%) |
| **new `student_t`** | inconclusive (1083 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (15 failed: FitRefused: [constraint] The multivariate t likelihood is largest at n) | inconclusive (1517 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (1327 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (1900 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) |
| **new `merton_jump`** | inconclusive (1704 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (1009 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (1874 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (1900 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (1900 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) |
| **new `garch`** | inconclusive (1213 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (64 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (1227 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (1893 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (1900 failed: FitRefused: [constraint] Asset 1: The likelihood's maximum lies on a c) |
| **new `dcc`** | inconclusive (1900 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (1900 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (1900 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (1900 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (1900 failed: FitRefused: [constraint] Asset 1: The likelihood's maximum lies on a c) |
| **new `regime_switch`** | inconclusive (486 failed: FitRefused: [constraint] A transition probability lies on its edge (a ) | inconclusive (27 failed: FitRefused: [constraint] A transition probability lies on its edge (a ) | inconclusive (35 failed: FitRefused: [constraint] A transition probability lies on its edge (a ) | inconclusive (1900 failed: FitRefused: [too_many_assets] regime_switch fits one series (the repo') | inconclusive (1900 failed: FitRefused: [too_many_assets] regime_switch fits one series (the repo') |

## price path: power with a planted edge

| Generator | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| old `AntitheticAdapter` | reported 95.3% (94.1%-96.3%) | reported 98.9% (98.3%-99.4%) | reported 95.3% (94.1%-96.3%) | reported 80.9% (78.8%-82.9%) | reported 100.0% (99.8%-100.0%) |
| old `BlockBootstrapGenerator` | reported 95.4% (94.2%-96.4%) | reported 98.8% (98.1%-99.3%) | reported 66.7% (64.2%-69.1%) | reported 81.2% (79.1%-83.1%) | reported 3.8% (2.8%-4.9%) |
| old `GarchGenerator` | reported 95.2% (94.0%-96.3%) | reported 98.9% (98.3%-99.4%) | reported 95.2% (94.0%-96.3%) | reported 81.3% (79.2%-83.2%) | reported 89.2% (87.5%-90.7%) |
| old `GaussianGenerator` | reported 95.2% (93.9%-96.2%) | reported 98.9% (98.3%-99.4%) | reported 95.2% (94.0%-96.2%) | reported 81.0% (78.9%-82.9%) | reported 100.0% (99.8%-100.0%) |
| old `HistoricalReplayGenerator` | reported 0.0% (0.0%-0.2%) | reported 0.0% (0.0%-0.2%) | reported 0.0% (0.0%-0.2%) | reported 0.0% (0.0%-0.2%) | reported 0.0% (0.0%-0.2%) |
| old `JumpOverlayAdapter` | reported 94.4% (93.1%-95.5%) | reported 98.7% (98.0%-99.2%) | reported 66.4% (63.9%-68.8%) | reported 79.3% (77.2%-81.4%) | reported 3.8% (2.8%-4.9%) |
| old `LambertWTailAdapter` | reported 95.2% (94.0%-96.2%) | reported 98.9% (98.3%-99.4%) | reported 95.2% (94.0%-96.2%) | reported 80.9% (78.8%-82.9%) | reported 100.0% (99.8%-100.0%) |
| old `MultivariateGenerator` | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | reported 81.0% (78.9%-83.0%) | reported 3.3% (2.5%-4.4%) |
| old `PermutationGenerator` | reported 95.0% (93.8%-96.1%) | reported 98.8% (98.2%-99.3%) | reported 95.6% (94.5%-96.6%) | reported 80.9% (78.8%-82.9%) | reported 100.0% (99.8%-100.0%) |
| old `SobolGaussianGenerator` | reported 95.5% (94.3%-96.5%) | reported 99.0% (98.4%-99.5%) | reported 95.3% (94.1%-96.3%) | reported 81.4% (79.3%-83.4%) | inconclusive (2500 failed: ValueError: Maximum supported dimensionality is 21201.) |
| old `SobolMultivariateGenerator` | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | inconclusive (2500 failed: ValueError: cov must be (1, 1) to match mu, got ()) | reported 81.2% (79.1%-83.2%) | inconclusive (2500 failed: ValueError: Maximum supported dimensionality is 21201.) |
| **new `iid_resample`** | reported 95.1% (93.9%-96.1%) | reported 98.9% (98.2%-99.3%) | reported 95.4% (94.2%-96.4%) | reported 81.4% (79.4%-83.4%) | reported 3.8% (2.9%-4.9%) |
| **new `permutation`** | reported 95.5% (94.3%-96.5%) | reported 98.8% (98.1%-99.3%) | reported 95.8% (94.6%-96.7%) | reported 81.7% (79.6%-83.7%) | reported 100.0% (99.8%-100.0%) |
| **new `block_bootstrap`** | reported 95.2% (93.9%-96.2%) | reported 98.8% (98.2%-99.3%) | reported 72.1% (69.7%-74.4%) | reported 81.6% (79.5%-83.5%) | reported 4.3% (3.3%-5.4%) |
| **new `gbm`** | reported 95.3% (94.1%-96.3%) | reported 98.8% (98.2%-99.3%) | reported 95.4% (94.2%-96.4%) | reported 80.5% (78.4%-82.5%) | reported 3.7% (2.8%-4.8%) |
| **new `student_t`** | inconclusive (1468 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (10 failed: FitRefused: [constraint] The multivariate t likelihood is largest at n) | inconclusive (2029 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (1743 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) | inconclusive (2500 failed: FitRefused: [not_identified] The multivariate t likelihood still rises) |
| **new `merton_jump`** | inconclusive (2259 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (1341 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (2453 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (2500 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) | inconclusive (2500 failed: FitRefused: [negative_variance] A cumulant-matched variance is not pos) |
| **new `garch`** | inconclusive (1596 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (76 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (1563 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (2492 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (2500 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) |
| **new `dcc`** | inconclusive (2500 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (2500 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (2500 failed: FitRefused: [too_few_assets] DCC models correlation, so it needs at le) | inconclusive (2499 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) | inconclusive (2500 failed: FitRefused: [constraint] Asset 0: The likelihood's maximum lies on a c) |
| **new `regime_switch`** | inconclusive (638 failed: FitRefused: [no_convergence] Baum-Welch stopped at max_iter before the) | inconclusive (35 failed: FitRefused: [constraint] A transition probability lies on its edge (a ) | inconclusive (39 failed: FitRefused: [constraint] A transition probability lies on its edge (a ) | inconclusive (2500 failed: FitRefused: [too_many_assets] regime_switch fits one series (the repo') | inconclusive (2500 failed: FitRefused: [too_many_assets] regime_switch fits one series (the repo') |

## panel: false alarms with no true edge

| Generator | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| old `block_resampled_null` | pass 5.5% (4.2%-7.0%) | pass 4.8% (3.6%-6.2%) | fail 10.6% (8.8%-12.5%) | pass 4.3% (3.2%-5.7%) | too_cautious 0.0% (0.0%-0.3%) |
| old `shuffled_null` | pass 4.8% (3.6%-6.2%) | pass 4.4% (3.2%-5.7%) | fail 43.0% (40.1%-46.0%) | pass 4.6% (3.4%-6.0%) | fail 33.4% (30.6%-36.2%) |
| **new `panel_date_blocks`** | pass 4.7% (3.5%-6.1%) | pass 4.3% (3.2%-5.6%) | pass 5.4% (4.1%-6.8%) | pass 4.5% (3.3%-5.8%) | too_cautious 0.0% (0.0%-0.3%) |
| **new `panel_stock_resample`** | pass 4.8% (3.6%-6.2%) | pass 4.4% (3.3%-5.8%) | pass 6.1% (4.7%-7.6%) | fail 7.0% (5.6%-8.6%) | fail 37.4% (34.6%-40.3%) |
| **new `panel_two_way`** | pass 5.0% (3.8%-6.4%) | pass 4.2% (3.1%-5.5%) | fail 6.5% (5.2%-8.1%) | fail 6.7% (5.3%-8.4%) | fail 35.9% (33.1%-38.8%) |

## panel: power with a planted edge

| Generator | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| old `block_resampled_null` | reported 91.8% (90.3%-93.2%) | reported 99.9% (99.6%-100.0%) | reported 82.1% (80.1%-84.1%) | reported 63.0% (60.5%-65.5%) | reported 44.0% (41.5%-46.6%) |
| old `shuffled_null` | reported 92.5% (91.0%-93.8%) | reported 100.0% (99.7%-100.0%) | reported 92.0% (90.5%-93.3%) | reported 63.2% (60.7%-65.7%) | reported 93.4% (92.0%-94.6%) |
| **new `panel_date_blocks`** | reported 95.3% (94.1%-96.3%) | reported 99.2% (98.7%-99.6%) | reported 76.7% (74.4%-78.8%) | reported 80.0% (77.8%-82.0%) | reported 4.1% (3.1%-5.2%) |
| **new `panel_stock_resample`** | reported 95.4% (94.2%-96.4%) | reported 99.3% (98.8%-99.7%) | reported 48.2% (45.6%-50.8%) | reported 82.6% (80.6%-84.5%) | reported 89.1% (87.4%-90.6%) |
| **new `panel_two_way`** | reported 95.6% (94.4%-96.6%) | reported 99.4% (98.8%-99.7%) | reported 49.9% (47.3%-52.5%) | reported 84.7% (82.7%-86.5%) | reported 88.4% (86.7%-90.0%) |

## Reproduction of the audit

Every old rerun matched the audit's saved counts exactly.

