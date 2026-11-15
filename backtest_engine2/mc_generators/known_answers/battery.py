"""SPEC 5.3 item 4: each generator as a luck test's null, on mc_standard's known-answer families.

Same design as the audit's adapter (`mc_standard/audit/adapters.py`, `GeneratorNull`), so new and old rows
compare one to one: fit the generator to the made-up answer (scaled as a price path's returns, or the panel
itself), draw 199 answers, and rank the observed signal-times-answer score among the drawn ones (one-sided
Monte Carlo p-value). mc_standard's `measure_false_alarm` and `measure_power` give each repetition the same
stream as the audit's, so each repetition sees the same made-up data as the old generators did.

Generator settings come from `common.spec_for` (test fixtures). Two need a per-dataset rule, stated here:
- block lengths: the Politis-White stationary suggestion on the per-date cross-sectional mean of the answer,
  rounded, at least 1 and below the data length (G7: informed by mc_standard.blocks);
- regime_switch's start seed: drawn from the repetition's stream (S2).
A refused fit fails the repetition with its reason; the battery reports the failed count beside the rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mc_standard import CheckFailure, mc_pvalue, suggest_block_length
from mc_standard.known_answers.makers import PATH_SCALE, KnownData

from .common import fit, spec_for

SIMULATIONS = 199  # alpha (m + 1) = 10 at 5% (M2), as in the audit.
PATH_GENERATORS = ("iid_resample", "permutation", "block_bootstrap", "gbm", "student_t", "merton_jump", "garch",
                   "dcc", "regime_switch")
PANEL_GENERATORS = ("panel_date_blocks", "panel_stock_resample", "panel_two_way")


def _two_d(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1, 1) if a.ndim == 1 else a


def block_length_rule(values: np.ndarray) -> int:
    try:
        suggested = suggest_block_length(values.mean(axis=1))["stationary"]
    except CheckFailure:
        suggested = 1.0
    return int(min(max(1, round(suggested)), values.shape[0] - 1))


def battery_spec(name: str, values: np.ndarray, rng: np.random.Generator):
    if name in ("block_bootstrap", "panel_date_blocks"):
        return spec_for(name, block_length=block_length_rule(values))
    if name == "regime_switch":
        return spec_for(name, start_seed=int(rng.integers(0, 2**31 - 1)))
    return spec_for(name)


@dataclass(frozen=True)
class NewGeneratorNull:
    generator: str

    def __call__(self, data: KnownData, rng: np.random.Generator) -> float:
        answers = _two_d(data.answer) * (PATH_SCALE if data.kind == "price_path" else 1.0)
        signal = _two_d(data.signal)
        fitted = fit(battery_spec(self.generator, answers, rng), answers)
        paths = np.stack([fitted.sample(rng, n_steps=answers.shape[0]) for _ in range(SIMULATIONS)])
        if answers.shape[1] == 1:
            s, observed_answer, simulated = signal, answers, paths
        else:
            s = signal - signal.mean(axis=1, keepdims=True)
            observed_answer = answers - answers.mean(axis=1, keepdims=True)
            simulated = paths - paths.mean(axis=2, keepdims=True)
        observed = float(np.mean(s * observed_answer))
        draws = np.mean(s[None, :, :] * simulated, axis=(1, 2))
        return mc_pvalue(int(np.sum(draws >= observed)), SIMULATIONS).value
