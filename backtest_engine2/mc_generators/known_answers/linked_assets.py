"""SPEC 5.3 item 7: why did the old generators fail on linked assets (M3)? Investigated on the known-answer
data only, with new code; old code is not run here.

Hypothesis, from reading mc_standard/known_answers/makers.py: on `linked_assets` the signal has a part that
is constant over time per asset (tilt * loading_i), and the answer is factor_t * loading_i + noise. So the
luck test's statistic S = mean_t mean_i s~_it a~_it contains
    D = fbar * mean_i(c~_i l~_i)            (fbar: the realized mean of the factor; c_i the constant tilt)
which is pure luck (E[D] = 0) but is fixed by each asset's realized sample mean. A null then:
- that copies each asset's sample mean (fitted drift, or a bootstrap around the data) centres its draws on
  D, so the observed S is never extreme: too cautious, and power is lost;
- that drops the per-asset means (one pooled mean, as the old GARCH did) leaves D in S but not in the
  draws: too many false alarms;
- that permutes dates leaves D exactly unchanged in every draw, so it conditions on it: valid.
Each piece is measured below at a stated, reduced precision (this is an investigation, not a gate).
"""
from __future__ import annotations

from functools import partial

import numpy as np

from mc_standard import mc_pvalue, rate_interval, run_repetitions
from mc_standard.known_answers.makers import LINKED, PATH_SCALE, make

from .common import fit, spec_for

DRAWS = 99  # alpha (m + 1) = 5 at 5%, so the Monte Carlo test is exact (M2).


def _stat(signal, answers):
    s = signal - signal.mean(axis=1, keepdims=True)
    a = answers - answers.mean(axis=-1, keepdims=True)
    return np.mean(s * a, axis=(-2, -1))


def _drift_term(data):
    """D = fbar * mean_i(c~_i l~_i), recovered from the data: the part of S carried by per-asset means."""
    s = data.signal - data.signal.mean(axis=1, keepdims=True)
    a = data.answer - data.answer.mean(axis=1, keepdims=True)
    return float(np.mean(s.mean(axis=0) * a.mean(axis=0)))


NULLS = ("gbm_fitted_means", "gbm_zero_means", "gbm_zero_means_independent", "iid_resample", "permutation")


def _null_draws(name, data, rng):
    answers = data.answer * PATH_SCALE
    if name == "permutation":
        return np.stack([answers[rng.permutation(answers.shape[0])] for _ in range(DRAWS)])
    if name == "iid_resample":
        return np.stack([answers[rng.integers(0, answers.shape[0], answers.shape[0])] for _ in range(DRAWS)])
    fitted = fit(spec_for("gbm"), answers)
    if name == "gbm_zero_means":
        fitted = spec_for("gbm").direct(drift=np.zeros(answers.shape[1]),
                                        covariance=np.array(fitted.fit_record["covariance"]), time_step="1 row")
    if name == "gbm_zero_means_independent":  # Like a per-asset model with a pooled zero mean (old GARCH).
        fitted = spec_for("gbm").direct(drift=np.zeros(answers.shape[1]),
                                        covariance=np.diag(np.diag(fitted.fit_record["covariance"])),
                                        time_step="1 row")
    return np.stack([fitted.sample(rng, n_steps=answers.shape[0]) for _ in range(DRAWS)])


def _rep(name, version, rng, k):
    data = make("linked_assets", version, "price_path", rng)
    observed = float(_stat(data.signal, data.answer * PATH_SCALE))
    draws = _stat(data.signal, _null_draws(name, data, rng))
    p = mc_pvalue(int(np.sum(draws >= observed)), DRAWS).value
    return [p, observed, float(draws.mean()), _drift_term(data) * PATH_SCALE]


def _decomposition_rep(rng, k):
    data = make("linked_assets", "no_edge", "price_path", rng)
    return [float(_stat(data.signal, data.answer)), _drift_term(data)]


def investigate(*, runs: int, workers: int, seed: int) -> dict:
    decomposition = run_repetitions(_decomposition_rep, master_seed=seed, namespace="linked/decomposition",
                                    count=runs, workers=workers, max_failed_share=0.0, guard=None).values
    s, d = decomposition[:, 0], decomposition[:, 1]
    out = {"runs": runs, "draws_per_test": DRAWS, "maker_settings": LINKED,
           "share_of_var_S_from_D": float(np.var(d) / np.var(s)), "corr_S_D": float(np.corrcoef(s, d)[0, 1]),
           "nulls": {}}
    for name in NULLS:
        row = {}
        for version, measure in (("no_edge", "false_alarm"), ("planted", "power")):
            v = run_repetitions(partial(_rep, name, version), master_seed=seed, namespace=f"linked/{name}/{version}",
                                count=runs, workers=workers, max_failed_share=0.0, guard=None).values
            row[measure] = rate_interval(int(np.sum(v[:, 0] <= 0.05)), len(v), confidence=0.99).to_dict()
            if version == "no_edge":
                # How far the null's centre moves with D: slope of (null mean) on D across datasets.
                row["slope_null_centre_on_D"] = float(np.polyfit(v[:, 3], v[:, 2], 1)[0])
                row["slope_observed_on_D"] = float(np.polyfit(v[:, 3], v[:, 1], 1)[0])
        out["nulls"][name] = row
    return out
