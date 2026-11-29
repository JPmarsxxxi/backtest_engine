"""Settings by stated rules and tests at 5%, from fewer to more (selection/SPEC.md S14).

source: SPEC S14 and the user's answers A4 / A5 (BUILD_LOG). LR tests use chi-square limits with the number of
added parameters (Bollerslev 1986 sec. 5 fits the nested models by ML; the LR's chi-square limit is the standard
one for interior nested parameters). Order (fewer to more, Ryden et al. 1998 sec. 4.2's practice): mean first
(constant vs AR(1)), then asymmetry given the chosen mean, then the innovation law given both.

Several assets (BUILD_LOG B1, approved 2026-11-15): garch and dcc settings are shared by all assets; a richer setting is chosen when the
smallest per-asset p-value passes the Sidak bar over the assets.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from mc_standard import chunk_comparison, suggest_block_length, stream, CheckFailure

from ..base import FitRefused
from ..fitting import fit_nu_profile, std_t_logpdf
from .diagnose import ALPHA, TrainData, sidak

# source: user answers A4 (start/initial state, burn-in 0) and A5 (every other fixed value), BUILD_LOG.
FIXED = {"parameter_uncertainty": "fixed", "singular_covariance": "eigen", "drift_form": "log_drift",
         "jump_dependence": "independent", "nu_rule": "fit", "start": "last_fitted", "initial_state": "last_filtered",
         "burn_in": 0, "n_starts": 5, "tolerance": 1e-8, "max_iter": 2000, "start_rule": "kmeans"}
NEVER = {"innovation": "resampled", "jump_dependence": "common"}  # SPEC section 2: the selector never chooses these.


def _garch_fits(x: np.ndarray, mean: str, asymmetry: str) -> dict:
    from ..garch import fit_asset
    settings = {"mean": mean, "asymmetry": asymmetry, "innovation": "normal", "nu_rule": None, "nu": None,
                "start": "last_fitted", "burn_in": 0, "parameter_uncertainty": "fixed"}
    return fit_asset(x, settings, with_errors=False)


def _lr(ll_big: float, ll_small: float, df: int) -> dict:
    lr = max(0.0, 2 * (ll_big - ll_small))
    return {"lr": lr, "df": df, "p": float(stats.chi2.sf(lr, df))}


def garch_settings(data: TrainData) -> dict:
    """S14 for `garch` / `dcc`: mean, then asymmetry (and its sign), then innovation law."""
    series = data.series() if data.kind == "panel" else [(f"asset_{i}", data.returns[:, i])
                                                         for i in range(data.returns.shape[1])]
    tests: dict = {"mean": {}, "asymmetry": {}, "innovation": {}}
    # Mean: AR(1) against constant on the same rows (AR(1) conditions on the first row, so the constant model is
    # fitted on rows 1..n).
    p_mean = []
    for name, x in series:
        try:
            small = _garch_fits(x[1:], "constant", "off")
            big = _garch_fits(x, "ar1", "off")
            row = _lr(big["loglik"], small["loglik"], 1)
        except FitRefused as refused:
            row = {"refused": refused.code, "p": 1.0, "note": "a refused fit keeps the simpler setting (S15)"}
        tests["mean"][name] = row
        p_mean.append(row["p"])
    mean = "ar1" if sidak(p_mean) <= ALPHA else "constant"
    # Asymmetry: GJR against GARCH. The indicator goes on the side whose shocks have the larger fitted coefficient
    # (the 'positive' and 'negative' forms are the same model with the coefficients swapped).
    p_asym, votes = [], []
    for name, x in series:
        try:
            small = _garch_fits(x, mean, "off")
            big = _garch_fits(x, mean, "positive")
            row = _lr(big["loglik"], small["loglik"], 1)
            row["indicator_on"] = "positive" if big["a_ind"] >= big["a_free"] else "negative"
            votes.append(row["indicator_on"])
        except FitRefused as refused:
            row = {"refused": refused.code, "p": 1.0, "note": "a refused fit keeps the simpler setting (S15)"}
        tests["asymmetry"][name] = row
        p_asym.append(row["p"])
    if sidak(p_asym) <= ALPHA:
        best = min(range(len(series)), key=lambda i: p_asym[i])
        asymmetry = tests["asymmetry"][series[best][0]]["indicator_on"]
    else:
        asymmetry = "off"
    # Innovation: student_t (nu fitted) if the standardized residuals reject normal: nu's profile has an interior
    # maximum below the grid top and the profile LR against the top rejects at 5% (Lange et al. 1989).
    p_law = []
    for name, x in series:
        try:
            z = _garch_fits(x, mean, asymmetry if asymmetry != "off" else "off")["z"]
            prof = fit_nu_profile(lambda nu: float(np.sum(std_t_logpdf(z, nu))), what="standardized residuals t")
            row = _lr(prof["loglik_max"], prof["loglik"][-1], 1)
            row.update(nu=prof["nu_hat"], interval=prof["profile_interval_95"])
        except FitRefused as refused:
            row = {"refused": refused.code, "p": 1.0 if refused.code == "not_identified" else 0.0,
                   "found": repr(refused.found)}
        tests["innovation"][name] = row
        p_law.append(row["p"])
    innovation = "student_t" if sidak(p_law) <= ALPHA else "normal"
    chosen = {"mean": mean, "asymmetry": asymmetry, "innovation": innovation,
              "nu_rule": "fit" if innovation == "student_t" else None, "nu": None, "start": FIXED["start"],
              "burn_in": FIXED["burn_in"], "parameter_uncertainty": FIXED["parameter_uncertainty"]}
    return {"settings": chosen, "tests": tests,
            "source": "S14: LR AR(1) vs constant, LR GJR vs GARCH (sign from the fitted indicator), t if the "
                      "standardized residuals reject normal; chi-square(1) at 5%, Sidak over assets (B1)"}


def block_settings(data: TrainData, hold_rows: int) -> dict:
    """source: S14 / STW 1999 (stationary bootstrap, Politis-Romano) and Politis-White 2004 (with the PPW 2009
    correction): method 'stationary', block_length = max(hold horizon in rows, Politis-White suggestion on the
    per-date cross-sectional mean, as the record's rule); half and double run as STW's sensitivity table."""
    if hold_rows is None or int(hold_rows) < 1:
        raise CheckFailure("Q7", "The hold horizon in rows must be stated.", hold_rows, ">= 1")
    try:
        suggested = float(suggest_block_length(data.returns.mean(axis=1))["stationary"])
    except CheckFailure as failure:
        suggested, note = None, f"no Politis-White suggestion ({failure})"
    else:
        note = "Politis-White stationary suggestion (corrected constant, PPW 2009)"
    length = max(int(hold_rows), int(math.ceil(suggested)) if suggested else 1)
    n = data.returns.shape[0]
    comparison = chunk_comparison(length, n)  # G5 if the length is impossible for this data.
    return {"settings": {"method": "stationary", "block_length": length},
            "sensitivity_lengths": [max(1, length // 2), min(2 * length, n - 1)],
            "politis_white": suggested, "hold_rows": int(hold_rows), "note": note, "chunk_comparison": comparison,
            "record_note": "the record's block rule uses the Politis-White suggestion alone; this rule's blocks are "
                           "never shorter than the record's (BUILD_LOG Stage 1)"}


MAX_STATES = 3  # source: Ryden et al. 1998 sec. 5.1: three against four was not tested ("computing time ...
#                would have been prohibitive"), so their sequence ends at three states; this one does too.


def _hmm_fit(x: np.ndarray, k: int, seed: int) -> dict:
    """The repo's Baum-Welch fit with the A5 settings (as diagnose.regime_lr), no edge refusal, so the LR exists on
    every bootstrap sample. k = 1 is the i.i.d. normal MLE."""
    if k == 1:
        mu, var = float(x.mean()), float(np.mean((x - x.mean()) ** 2))
        return {"k": 1, "ll": -0.5 * x.size * (math.log(2 * math.pi * var) + 1), "mu": np.array([mu]),
                "var": np.array([var]), "G": np.ones((1, 1))}
    from ..regime import _hmm
    fit = _hmm().fit(np.ascontiguousarray(x), n_components=k, n_init=FIXED["n_starts"], max_iter=FIXED["max_iter"],
                     tol=FIXED["tolerance"], seed=int(seed), persistent=False)
    return {"k": k, "ll": float(fit["ll"]), "mu": np.asarray(fit["mu"], float), "var": np.asarray(fit["var"], float),
            "G": np.asarray(fit["G"], float)}


def _simulate_hmm(fit: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """n rows from the fitted k-state model, chain started from its stationary law (Hamilton 1989 sec. 4.1)."""
    from ..regime import stationary
    k = fit["k"]
    if k == 1:
        return fit["mu"][0] + math.sqrt(fit["var"][0]) * rng.standard_normal(n)
    cum = np.cumsum(fit["G"], axis=1)
    u = rng.random(n)
    s = np.empty(n, dtype=np.int64)
    s[0] = int(np.searchsorted(np.cumsum(stationary(fit["G"])), u[0], side="right"))
    for t in range(1, n):
        s[t] = int(np.searchsorted(cum[s[t - 1]], u[t], side="right"))
    s = np.minimum(s, k - 1)
    return fit["mu"][s] + np.sqrt(fit["var"][s]) * rng.standard_normal(n)


def regime_settings(data: TrainData, *, master_seed: int) -> dict:
    """S14: n_states by bootstrap LR 1 vs 2, then 2 vs 3, stopping at the first non-rejection at 5% (Ryden et al.
    1998 sec. 4.2: parametric bootstrap from the fitted d-state model, p = (k+1)/(K+1)); K by the Besag-Clifford
    sequential stop (V1); bootstrap length m = n (V2: Ryden's m-out-of-n caveat is reported). One series only: the
    repo's HMM is univariate. If one state is kept, regime_switch still runs with
    2 states and carries a loud warning (user decision R1)."""
    from .diagnose import run_sequential
    seed = int(stream(master_seed, "settings/regime_switch/start_seed", 0).integers(0, 2**31 - 1))
    base = {"state_law": "normal", "nu": None, "n_starts": FIXED["n_starts"], "tolerance": FIXED["tolerance"],
            "max_iter": FIXED["max_iter"], "start_rule": FIXED["start_rule"], "start_seed": seed,
            "initial_state": FIXED["initial_state"], "parameter_uncertainty": FIXED["parameter_uncertainty"]}
    series = data.series()
    if len(series) != 1:
        return {"settings": None, "status": "not_applicable", "fixed": base,
                "reason": f"regime_switch fits one series (the repo's HMM is univariate); this data has {len(series)}"}
    name, x = series[0]
    tests, chosen = [], None
    for d in range(1, MAX_STATES):
        small, big = _hmm_fit(x, d, seed), _hmm_fit(x, d + 1, seed)
        observed = max(0.0, 2 * (big["ll"] - small["ll"]))

        def draw(rng, small=small, d=d, n=x.size):
            sim = _simulate_hmm(small, n, rng)
            s = int(rng.integers(0, 2**31 - 1))
            return max(0.0, 2 * (_hmm_fit(sim, d + 1, s)["ll"] - _hmm_fit(sim, d, s)["ll"]))
        est = run_sequential(draw, observed, namespace=f"settings/regime_switch/{d}_vs_{d + 1}",
                             master_seed=master_seed, alpha=ALPHA)
        tests.append({"test": f"{d} vs {d + 1} states", "lr": observed, **est})
        if est["p_value"] > ALPHA:
            chosen = d
            break
    if chosen is None:
        chosen = MAX_STATES
        tests.append({"note": f"{MAX_STATES} states kept: Ryden et al. stop at three (sec. 5.1)"})
    source = ("S14 / Ryden et al. 1998 sec. 4.2: parametric bootstrap LR, sequence stopped at the first "
              "non-rejection at 5%; Besag-Clifford sequential count (V1); m = n (V2: Ryden used m-out-of-n because "
              "the full bootstrap's consistency needs a smoothness condition 'difficult to verify')")
    if chosen == 1:
        # User decision R1 (2026-11-16): run at the generator's minimum of two states, flagged loudly.
        return {"settings": dict(base, n_states=2), "status": "chosen_with_warning", "tests": tests,
                "source": source,
                "warning": "WARNING: the regime test kept ONE state (no regimes found on TRAIN), but regime_switch "
                           "needs at least two, so it runs with 2. On one-state data its fit is not consistent "
                           "(Ryden et al. 1998 sec. 4.2), so read this null with suspicion: something about the "
                           "regime-switch null on this data is likely wrong."}
    return {"settings": dict(base, n_states=chosen), "status": "chosen", "tests": tests, "source": source}


def fixed_settings(name: str) -> dict:
    """Generators whose settings are all fixed values (A5)."""
    return {"gbm": {"parameter_uncertainty": FIXED["parameter_uncertainty"],
                    "singular_covariance": FIXED["singular_covariance"]},
            "student_t": {"nu_rule": "fit", "nu": None, "parameter_uncertainty": FIXED["parameter_uncertainty"]},
            "merton_jump": {"jump_dependence": FIXED["jump_dependence"], "drift_form": FIXED["drift_form"],
                            "parameter_uncertainty": FIXED["parameter_uncertainty"],
                            "singular_covariance": FIXED["singular_covariance"]},
            "iid_resample": {}, "permutation": {}, "panel_stock_resample": {}, "panel_two_way": {}}[name]


def choose_settings(names: list[str], data: TrainData, *, master_seed: int) -> dict:
    """Settings for each eligible generator, with the tests that chose them."""
    out, garch_cache = {}, None
    for name in names:
        if name in ("garch", "dcc"):
            garch_cache = garch_cache or garch_settings(data)
            out[name] = garch_cache
        elif name in ("block_bootstrap", "panel_date_blocks"):
            out[name] = block_settings(data, data.hold_rows)
        elif name == "regime_switch":
            out[name] = regime_settings(data, master_seed=master_seed)
        else:
            out[name] = {"settings": fixed_settings(name), "source": "A5 fixed values"}
    return out



