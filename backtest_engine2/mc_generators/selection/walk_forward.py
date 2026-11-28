"""Walk-forward weighted refits (selection/SPEC.md S8, S9, S16).

S8: each scored block's null is fitted only on allowed rows dated strictly before the block's first row. A fit
that would see a row on or after that date, or a sealed row, raises before fitting (edge case 5).
S9: fits are exponentially weighted, w = f^(t - n), f = 1 - 1/N_e (Nystrup et al. 2018 eqs. 3-4). N_e is chosen
from the grid 3M, 6M, 1Y, 2Y, 4Y (rows = years x bars per year) by the weighted fit's predictive log-likelihood on
the most recent block before the simulated one, fitted on rows before that block. A grid value longer than the
rows available is skipped and stated (edge case 12). Resamplers and panels use the N_e chosen by gbm (A2; for
panels gbm is fitted on the per-date cross-sectional mean).
S16: too little data before a block -> no null for that generator on that block, with the reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special, stats

from mc_standard import CheckFailure

from ..base import FitRefused, exponential_weights

GRID_YEARS = {"3M": 0.25, "6M": 0.5, "1Y": 1.0, "2Y": 2.0, "4Y": 4.0}  # source: SPEC S9.
MIN_ROWS = {"gbm": 3, "student_t": 3, "merton_jump": 5, "garch": 30, "dcc": 30, "regime_switch": 50,
            "iid_resample": 2, "permutation": 2, "block_bootstrap": 2, "panel_date_blocks": 2,
            "panel_stock_resample": 2, "panel_two_way": 3}  # Each generator's own `prepare(min_dates=...)`.
LIKELIHOOD_MODELS = ("gbm", "student_t", "merton_jump", "garch", "dcc", "regime_switch")


def grid_rows(bars_per_year: float) -> dict[str, int]:
    return {k: int(round(v * bars_per_year)) for k, v in GRID_YEARS.items()}


def make_spec(name: str, settings: dict):
    from .. import dcc, garch, gaussian, heavy, jumps, panels, regime, resample
    return {"gbm": gaussian.Gbm, "student_t": heavy.StudentT, "merton_jump": jumps.MertonJump, "garch": garch.Garch,
            "dcc": dcc.Dcc, "regime_switch": regime.RegimeSwitch, "iid_resample": resample.IidResample,
            "permutation": resample.Permutation, "block_bootstrap": resample.BlockBootstrap,
            "panel_date_blocks": panels.PanelDateBlocks, "panel_stock_resample": panels.PanelStockResample,
            "panel_two_way": panels.PanelTwoWay}[name](**settings)


# ------------------------------------------------------------------------------------------ predictive likelihood
def predictive_loglik(fitted, new: np.ndarray) -> float:
    """Log density of rows after the fit, given the fit and its end-of-fit state (S9). Only the fitted parameters
    and state are used, never the new rows' own values beyond the row being scored."""
    name, p = fitted.name, fitted.params
    new = np.asarray(new, dtype=float).reshape(new.shape[0], -1)
    if name == "gbm":
        return float(stats.multivariate_normal(p["drift"], p["covariance"], allow_singular=True).logpdf(new).sum())
    if name == "student_t":
        k = new.shape[1]
        nu, inv = p["nu"], np.linalg.inv(p["psi"])
        c = new - p["mu"]
        delta = np.einsum("ij,jk,ik->i", c, inv, c)
        logdet = np.linalg.slogdet(p["psi"])[1]
        return float(np.sum(special.gammaln((nu + k) / 2) - special.gammaln(nu / 2) - k / 2 * np.log(math.pi * nu)
                            - logdet / 2 - (nu + k) / 2 * np.log1p(delta / nu)))
    if name == "merton_jump":
        return _merton_loglik(p, new)
    if name == "garch":
        return float(sum(_garch_path_loglik(f, new[:, i], fitted.settings) for i, f in enumerate(p["fits"])))
    if name == "dcc":
        return _dcc_loglik(fitted, new)
    if name == "regime_switch":
        from ..regime import _per_step_loglik
        delta = p["filtered_last"] @ p["G"]  # One step ahead of the last filtered state.
        return float(_per_step_loglik(np.ascontiguousarray(new[:, 0]), p["mu"], p["var"], p["G"], delta)[0].sum())
    raise CheckFailure("Q7", "This generator has no predictive likelihood; it uses gbm's N_e (A2).", name,
                       list(LIKELIHOOD_MODELS))


def _merton_loglik(p: dict, new: np.ndarray) -> float:
    """Per asset, a Poisson mixture of normals (Press 1967 eq. II.1), counts truncated where the Poisson tail is
    below 1e-12. Assets are scored one at a time: the jump counts are independent across assets (Merton sec. 3),
    and the diffusion's cross-asset covariance is not used in this score (stated)."""
    total = 0.0
    var = np.diag(p["diffusion_cov"])
    for i in range(new.shape[1]):
        lam, theta, s2 = p["lambda"][i], p["theta"][i], p["s2_sq"][i]
        top = int(stats.poisson.isf(1e-12, lam)) + 1
        counts = np.arange(top + 1)
        logw = stats.poisson.logpmf(counts, lam)
        x = new[:, i][:, None]
        dens = stats.norm.logpdf(x, p["m"][i] + counts * theta, np.sqrt(var[i] + counts * s2))
        total += float(special.logsumexp(dens + logw, axis=1).sum())
    return total


def _garch_path_loglik(f: dict, r: np.ndarray, settings: dict) -> float:
    """Gaussian (or unit-variance t) one-step densities, starting from the end-of-fit state (h_next, r_last)."""
    h, last = f["h_next"], f["r_last"]
    out = 0.0
    nu = f.get("nu")
    for x in r:
        mean = f["c"] + f["phi"] * last
        e = x - mean
        if settings["innovation"] == "student_t":
            out += float(stats.t.logpdf(e / math.sqrt(h * (nu - 2) / nu), nu) - 0.5 * math.log(h * (nu - 2) / nu))
        else:
            out += -0.5 * (math.log(2 * math.pi * h) + e * e / h)
        ind = e > 0 if f["sign"] > 0 else e < 0
        h = f["omega"] + (f["a_ind"] if ind else f["a_free"]) * e * e + f["beta"] * h
        last = x
    return out


def _dcc_loglik(fitted, new: np.ndarray) -> float:
    """Per-asset GARCH densities (from the end-of-fit state) plus the correlation part (Engle 2002 eq. 29),
    continuing Q from its end-of-fit value."""
    p = fitted.params
    total, eps = 0.0, np.empty_like(new)
    for i, f in enumerate(p["fits"]):
        total += _garch_path_loglik(f, new[:, i], dict(fitted.settings, innovation="normal"))
        h, last = f["h_next"], f["r_last"]
        for t, x in enumerate(new[:, i]):
            e = x - f["c"] - f["phi"] * last
            eps[t, i] = e / math.sqrt(h)
            ind = e > 0 if f["sign"] > 0 else e < 0
            h = f["omega"] + (f["a_ind"] if ind else f["a_free"]) * e * e + f["beta"] * h
            last = x
    s, a, b, q = p["s"], p["a"], p["b"], p["q_next"].copy()
    for t in range(eps.shape[0]):
        if t > 0:
            q = (1 - a - b) * s + a * np.outer(eps[t - 1], eps[t - 1]) + b * q
        d = 1 / np.sqrt(np.diag(q))
        r = q * np.outer(d, d)
        sign, logdet = np.linalg.slogdet(r)
        total += -0.5 * (logdet + eps[t] @ np.linalg.solve(r, eps[t]) - eps[t] @ eps[t])
    return float(total)


# ------------------------------------------------------------------------------------------ walk forward
@dataclass(frozen=True)
class Block:
    """A scored block: rows [start, end) of the allowed series."""
    name: str
    start: int
    end: int


def guard_rows(dates: list[str], fit_end: int, block: Block, sealed_dates) -> None:
    """S8 / edge case 5: every fit row is dated strictly before the block's first row and none is sealed."""
    from mc_standard import check_sealed
    if fit_end > block.start or (fit_end > 0 and dates[fit_end - 1] >= dates[block.start]):
        raise CheckFailure("Q6", "A fit would use a row on or after the block's first date.",
                           {"block": block.name, "fit_last": dates[max(fit_end - 1, 0)], "block_first": dates[block.start]},
                           "fit rows strictly before the block")
    if fit_end:
        check_sealed([dates[0][:10], dates[fit_end - 1][:10]], list(sealed_dates))  # Seals are whole dates.


def choose_ne(name: str, settings: dict, values: np.ndarray, dates: list[str], block: Block, *,
              bars_per_year: float, sealed_dates, kind: str) -> dict:
    """S9: N_e by the predictive log-likelihood on the most recent block before `block`, of the same length, fitted
    on rows before that block. Resamplers and panels use gbm's choice (A2)."""
    scorer = name if name in LIKELIHOOD_MODELS else "gbm"
    scorer_settings = settings if scorer == name else {"parameter_uncertainty": "fixed",
                                                       "singular_covariance": "eigen"}
    x = values.mean(axis=1, keepdims=True) if (kind == "panel" and scorer == "gbm") else values
    length = block.end - block.start
    val_start = block.start - length
    rows, skipped, scores = grid_rows(bars_per_year), {}, {}
    if val_start < MIN_ROWS[scorer]:
        return {"n_effective": None, "reason": f"{block.start} rows before the block: too few for a validation "
                                               f"block of {length} rows plus {MIN_ROWS[scorer]} fit rows"}
    for label, n_e in rows.items():
        if n_e > val_start:
            skipped[label] = f"N_e {n_e} rows is longer than the {val_start} rows before the validation block"
            continue
        try:
            fitted = make_spec(scorer, scorer_settings).fit(
                x[:val_start], weights=exponential_weights(val_start, n_e), dates=dates[:val_start],
                learning_window=[dates[0][:10], dates[val_start - 1][:10]], sealed_dates=list(sealed_dates))
            scores[label] = predictive_loglik(fitted, x[val_start:block.start])
        except FitRefused as refused:
            skipped[label] = f"refused: {refused.code}"
    if not scores:
        return {"n_effective": None, "skipped": skipped,
                "reason": "no N_e grid value could be scored (edge case 12): "
                          + "; ".join(f"{k}: {v}" for k, v in skipped.items())}
    best = max(scores, key=scores.get)
    return {"n_effective": rows[best], "label": best, "scores": scores, "skipped": skipped, "scored_by": scorer,
            "validation_rows": [dates[val_start], dates[block.start - 1]]}


def fit_for_block(name: str, settings: dict, values: np.ndarray, dates: list[str], block: Block, *,
                  bars_per_year: float, sealed_dates, kind: str) -> dict:
    """The weighted fit used for one block's null, or the S16 reason it has none."""
    guard_rows(dates, block.start, block, sealed_dates)
    choice = choose_ne(name, settings, values, dates, block, bars_per_year=bars_per_year, sealed_dates=sealed_dates,
                       kind=kind)
    need = MIN_ROWS[name]
    if choice["n_effective"] is None:
        return {"fitted": None, "ne": choice, "reason": choice["reason"]}
    if block.start < max(need, choice["n_effective"]):
        return {"fitted": None, "ne": choice,
                "reason": f"{block.start} rows before the block, {name} needs {max(need, choice['n_effective'])} "
                          f"(its minimum {need} and one N_e)"}
    try:
        fitted = make_spec(name, settings).fit(
            values[:block.start], weights=exponential_weights(block.start, choice["n_effective"]),
            dates=dates[:block.start], learning_window=[dates[0][:10], dates[block.start - 1][:10]],
            sealed_dates=list(sealed_dates))
    except FitRefused as refused:
        return {"fitted": None, "ne": choice, "reason": f"refused: {refused.code}: {refused.message}"}
    return {"fitted": fitted, "ne": choice, "reason": None}
