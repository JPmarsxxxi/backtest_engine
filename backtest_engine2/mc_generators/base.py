"""The generator contract (SPEC section 3).

Every generator is two objects. The spec holds settings, every judgement value stated, with no
defaults. `fit` (or `direct`) returns a fitted generator that only samples:

    spec = SomeGenerator(**settings)
    fitted = spec.fit(returns, weights=..., dates=..., learning_window=..., sealed_dates=...)
    paths = fitted.sample(rng, n_steps=...)   # log returns, (n_steps, n_assets); only rng is used
    fitted.card                               # a filled mc_standard.GeneratorCard
    fitted.fit_record                         # parameters, standard errors, constraint checks, method

`weights` is required and keyword-only: `None` states equal weights; otherwise one positive weight per
row, and the fit maximises the weighted log-likelihood sum w_n l_n (Nystrup et al. 2018 eq. 3) or, for
resamplers, draws rows with probability proportional to w_n (Boudoukh, Richardson, Whitelaw 1998).

Refusals are structured: `FitRefused` names the problem, what was found and what may be done
next. Rules that mc_standard owns are raised through it (Q6 sealed dates, B3 dates outside the
learning window, Q7 a missing judgement value, G5 an impossible block length).
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Sequence

import numpy as np

from mc_standard import CheckFailure, GeneratorCard, check_sealed, stream

from . import claims as _claims

MEASURE = "real_world"
_NO_CLAMP = "Do not clamp, jitter or retry with weaker settings to get past this."

# code -> (title, next steps). A refusal always carries one of these codes.
REFUSALS: dict[str, tuple[str, tuple[str, ...]]] = {
    "input_shape": ("Input has an impossible shape or order", (
        "Pass returns as a (dates, assets) array of finite numbers, with one strictly increasing date per row.",)),
    "missing_values": ("Input holds missing values", (
        "Filling them in, or dropping dates or assets, is the user's decision. Pass clean data.",)),
    "constraint": ("The fitted values break the model's constraint", (
        _NO_CLAMP, "Report the refusal. A different generator, or different data chosen by the user, are the options.")),
    "not_positive_definite": ("A covariance or correlation matrix is not positive definite", (
        _NO_CLAMP, "If the matrix is singular because there are few dates, state singular_covariance='eigen' "
        "(rank goes on the card), or use fewer assets or more dates, as the user decides.")),
    "no_convergence": ("The optimizer did not converge", (
        "The last iterate is not a fit. Report the optimizer message; the user decides what to change.",)),
    "negative_variance": ("A moment-matched variance came out negative", (
        "Press set such values to zero; this build never does. Report the refusal: the data cannot support "
        "this jump model at this length.",)),
    "no_valid_root": ("The moment equations have no admissible solution", (
        "Report the refusal: no jump model of this form matches these cumulants.",)),
    "too_few_assets": ("This generator needs more assets than were given", (
        "Use a one-asset generator (for example garch instead of dcc), as the user decides.",)),
    "too_many_assets": ("This generator fits one series at a time", (
        "Pass one asset, or choose a multi-asset generator, as the user decides.",)),
    "too_few_dates": ("Too few dates to fit this model", (
        "Use more dates inside the learning window, or a simpler generator, as the user decides.",)),
    "not_identified": ("The likelihood has no interior maximum, so a parameter is not identified", (
        _NO_CLAMP, "Report the refusal with the profile shown; the user may fix the parameter or change generator.")),
    "unsupported": ("This combination has no source or tested code in this build", (
        "Use a supported setting; adding the missing method needs a source first.",)),
    "path_too_long": ("A path longer than the data was asked of a generator that cannot make one", (
        "Ask for at most as many steps as there are dates, or choose a resampler that draws with replacement.",)),
    "bad_setting": ("A setting has an impossible value", (
        "Correct the setting from the human or the spec; never invent it.",)),
}


class FitRefused(Exception):
    """A refusal. Carries everything a person, agent or report needs to act; never a silent fix."""

    def __init__(self, code: str, message: str, found: Any, expected: Any):
        if code not in REFUSALS:
            raise KeyError(f"unknown refusal code {code!r}")
        self.code = code
        self.message = message
        self.found = found
        self.expected = expected
        self.title, self.next_steps = REFUSALS[code]
        super().__init__(f"[{code}] {message} Found: {found!r}. Expected: {expected!r}.")

    def to_dict(self) -> dict:
        return {"code": self.code, "title": self.title, "message": self.message, "found": repr(self.found),
                "expected": repr(self.expected), "next_steps": list(self.next_steps)}


# ------------------------------------------------------------------------------------------ settings
def require(name: str, value: Any, allowed: Iterable[Any] | None = None) -> Any:
    """A judgement value must be stated (Q7). If `allowed` is given, it must be one of them."""
    if value is None:
        raise CheckFailure("Q7", f"Setting {name} must be stated by the human or the spec.", None,
                           list(allowed) if allowed is not None else "a stated value")
    if allowed is not None and value not in tuple(allowed):
        raise FitRefused("bad_setting", f"Setting {name} has an unknown value.", value, list(allowed))
    return value


def require_int(name: str, value: Any, *, minimum: int) -> int:
    require(name, value)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise FitRefused("bad_setting", f"Setting {name} must be a whole number of at least {minimum}.", value,
                         f">= {minimum}")
    return int(value)


def require_positive(name: str, value: Any) -> float:
    require(name, value)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not np.isfinite(value) \
            or value <= 0:
        raise FitRefused("bad_setting", f"Setting {name} must be a positive number.", value, "> 0")
    return float(value)


# ------------------------------------------------------------------------------------------ input
@dataclass(frozen=True)
class FitData:
    """Checked input: finite values, ordered dates inside the window, no sealed dates."""
    values: np.ndarray            # (dates, assets)
    dates: tuple[str, ...]
    learning_window: tuple[str, str]
    time_step: str
    single_column_input: bool     # True when a 1-D series was given


def _to_date(value: Any) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, np.datetime64):
        return dt.date.fromisoformat(str(value.astype("datetime64[D]")))
    if hasattr(value, "date") and callable(value.date):  # pandas Timestamp
        return value.date()
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except ValueError:
        raise FitRefused("input_shape", "A date is not an ISO date.", value, "YYYY-MM-DD") from None


def _to_stamp(value: Any) -> dt.datetime | dt.date:
    """A row label: an ISO date (daily rows) or an ISO date-time (intraday bars, 2026-11-16: the routine's signal
    specs are hourly or finer). Dates stay dates; anything with a time of day becomes a naive datetime."""
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, dt.date):
        return value
    if isinstance(value, np.datetime64):
        value = str(value)
    elif hasattr(value, "to_pydatetime"):  # pandas Timestamp
        return value.to_pydatetime().replace(tzinfo=None)
    text = str(value)
    if len(text) <= 10:
        return _to_date(text)
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "")).replace(tzinfo=None)
    except ValueError:
        raise FitRefused("input_shape", "A row label is not an ISO date or date-time.", value,
                         "YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS") from None


def _key(stamp: dt.datetime | dt.date) -> dt.datetime:
    return stamp if isinstance(stamp, dt.datetime) else dt.datetime.combine(stamp, dt.time())


def _as_array(returns: Any) -> np.ndarray:
    raw = returns.to_numpy() if hasattr(returns, "to_numpy") else returns
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        raise FitRefused("input_shape", "Returns are not numbers.", type(returns).__name__, "numbers") from None
    return array


def describe_time_step(dates: Sequence[dt.date]) -> str:
    """The card's time step, from the data. Gaps are not modelled: returns are per row (SPEC section 6)."""
    if len(dates) < 2:
        return "1 row (one date only)"
    if any(isinstance(d, dt.datetime) for d in dates):
        keys = [_key(d) for d in dates]
        gaps = np.diff(np.array([k.timestamp() for k in keys])) / 60.0
        median, low, high = float(np.median(gaps)), float(gaps.min()), float(gaps.max())
        text = f"1 row; rows are {median:g} minutes apart at the median"
        if low == high:
            return text + " and evenly spaced"
        return text + (f" (from {low:g} to {high:g}); returns are treated per row, so gaps such as closed hours "
                       "and weekends are ignored")
    gaps = np.diff(np.array([d.toordinal() for d in dates]))
    median, low, high = float(np.median(gaps)), int(gaps.min()), int(gaps.max())
    text = f"1 row; rows are {median:g} calendar days apart at the median"
    if low == high:
        return text + " and evenly spaced"
    return text + (f" (from {low} to {high}); returns are treated per row, so calendar gaps such as "
                   "weekends and holidays are ignored")


def prepare(returns: Any, *, dates: Any, learning_window: Any, sealed_dates: Any, min_dates: int = 2) -> FitData:
    """Check fit input. Sealed dates raise Q6, dates outside the stated window raise B3, NaN refuses."""
    if learning_window is None:
        raise CheckFailure("Q7", "learning_window must be stated.", None, "[start, end]")
    if sealed_dates is None:
        raise CheckFailure("Q7", "sealed_dates must be stated; use [] only if the spec says none exist.", None,
                           "a list of dates or [start, end] ranges")
    if dates is None:
        raise CheckFailure("Q7", "dates must be given, one per row of returns.", None, "a sequence of dates")
    check_sealed(learning_window, sealed_dates)  # Q6 if the window itself touches a sealed date.
    array = _as_array(returns)
    single = array.ndim == 1
    if single:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise FitRefused("input_shape", "Returns must be (dates, assets).", array.shape, "(dates, assets)")
    stamps = [_to_stamp(d) for d in list(dates)]
    date_list = [_to_date(s) for s in stamps]  # Seals and the window are checked on the date part.
    if len(date_list) != array.shape[0]:
        raise FitRefused("input_shape", "There must be one date per row.",
                         {"rows": array.shape[0], "dates": len(date_list)}, "equal counts")
    keys = [_key(s) for s in stamps]
    increasing = [b > a for a, b in zip(keys, keys[1:])]
    if not all(increasing):
        raise FitRefused("input_shape", "Dates must be strictly increasing and unique.",
                         increasing.index(False), "increasing dates")
    _refuse_sealed(date_list, sealed_dates)
    window = (_to_date(learning_window[0]), _to_date(learning_window[1]))
    outside = [d.isoformat() for d in date_list if not window[0] <= d <= window[1]]
    if outside:
        raise CheckFailure("B3", "Data holds dates outside the stated learning window.",
                           {"first_outside": outside[:5], "count": len(outside)},
                           f"every date within {window[0]} to {window[1]}")
    bad = np.argwhere(~np.isfinite(array))
    if bad.size:
        listed = [{"date": date_list[r].isoformat(), "asset": int(c)} for r, c in bad[:20]]
        raise FitRefused("missing_values", "Returns hold missing or infinite values.",
                         {"count": int(bad.shape[0]), "first": listed}, "finite values only")
    if array.shape[0] < min_dates:
        raise FitRefused("too_few_dates", "Too few dates for this generator.", array.shape[0], f">= {min_dates}")
    return FitData(array.copy(), tuple(s.isoformat() for s in stamps),
                   (window[0].isoformat(), window[1].isoformat()), describe_time_step(stamps), single)


def _refuse_sealed(dates: list[dt.date], sealed_dates: Iterable[Any]) -> None:
    for item in sealed_dates:
        pair = item if isinstance(item, (list, tuple)) else (item, item)
        start, end = _to_date(pair[0]), _to_date(pair[1])
        touched = [d.isoformat() for d in dates if start <= d <= end]
        if touched:
            raise CheckFailure("Q6", "Data holds a sealed date.", {"sealed": [str(pair[0]), str(pair[1])],
                                                                   "first_touched": touched[:3]},
                               "no sealed date in the data, not even one")


# ------------------------------------------------------------------------------------------ weights (S10)
def check_weights(weights: Any, n_rows: int) -> np.ndarray | None:
    """`None` states equal weights and returns None. Otherwise one finite, positive weight per row."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size != n_rows:
        raise FitRefused("input_shape", "There must be one weight per row.", {"rows": n_rows, "weights": w.shape},
                         "a 1-D array with one weight per row, or weights=None for equal weights")
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise FitRefused("bad_setting", "Weights must be finite and positive.",
                         {"min": float(np.nanmin(w)) if w.size else None, "non_finite": int(np.sum(~np.isfinite(w)))},
                         "every weight > 0")
    return w.copy()


def exponential_weights(n_rows: int, n_effective: float) -> np.ndarray:
    """w_n = f^(t - n) with f = 1 - 1/N_e, the newest row weighted 1 (Nystrup et al. 2018 eqs. 3-4). Their
    effective memory is N_e = 1 / (1 - f)."""
    n_rows = require_int("n_rows", n_rows, minimum=1)
    n_effective = require_positive("n_effective", n_effective)
    if n_effective <= 1:
        raise FitRefused("bad_setting", "The effective memory must exceed one row (f = 1 - 1/N_e > 0).",
                         n_effective, "> 1")
    f = 1.0 - 1.0 / n_effective
    return f ** np.arange(n_rows - 1, -1, -1, dtype=float)


def weights_record(w: np.ndarray | None, n_rows: int) -> dict:
    """The effective sample, reported with every fit (S10)."""
    if w is None:
        return {"given": False, "rows": int(n_rows), "effective_rows": float(n_rows),
                "note": "weights=None: equal weights, stated explicitly"}
    total = float(w.sum())
    return {"given": True, "rows": int(n_rows),
            "effective_rows": total / float(w.max()),
            "effective_rows_note": "sum of weights over the largest weight; for exponential weights this tends to "
                                   "N_e = 1/(1 - f) (Nystrup et al. 2018 eq. 4)",
            "kish_effective_rows": total**2 / float(np.sum(w**2)),
            "newest_weight_over_oldest": float(w[-1] / w[0])}


def weights_text(w: np.ndarray | None) -> str:
    """A sentence for the card when the fit was weighted; empty for equal weights."""
    if w is None:
        return ""
    return (f" Fitted with row weights (effective sample {w.sum() / w.max():.4g} of {w.size} rows), so the "
            "parameters describe the recent data more than the whole window.")


def row_probabilities(w: np.ndarray | None) -> np.ndarray | None:
    """Draw probabilities proportional to the weights; None when every weight is the same (a uniform draw)."""
    if w is None or np.all(w == w[0]):
        return None
    return w / w.sum()


def draw_rows(rng: np.random.Generator, n: int, size: Any, probabilities: np.ndarray | None) -> np.ndarray:
    """Row indices in [0, n): uniform when probabilities is None (rng.integers, as before weighting existed),
    otherwise by inverting the cumulative probabilities with uniform draws."""
    if probabilities is None:
        return rng.integers(0, n, size)
    cumulative = np.cumsum(probabilities)
    cumulative /= cumulative[-1]
    return np.minimum(np.searchsorted(cumulative, rng.random(size), side="right"), n - 1)


# ------------------------------------------------------------------------------------------ cards
def make_card(name: str, settings: dict, *, time_step: str, discretization: str, known_bias: str,
              learning_window: tuple[str, str] | None) -> GeneratorCard:
    """A card whose keeps and breaks come from the fixed claims table (SPEC acceptance 4)."""
    keeps, breaks = _claims.card_text(name, settings)
    return GeneratorCard(name=name, measure=MEASURE, time_step=time_step, discretization=discretization,
                         keeps=keeps, breaks=breaks, known_bias=known_bias, learning_window=learning_window)


# ------------------------------------------------------------------------------------------ fitted generators
class Fitted:
    """A fitted generator. Subclasses implement `_sample(rng, n_steps)`."""

    name: str = "generator"

    def __init__(self, *, card: GeneratorCard, fit_record: dict, n_assets: int, settings: dict):
        self.card = card
        self.fit_record = fit_record
        self.n_assets = int(n_assets)
        self.settings = dict(settings)

    def sample(self, rng: np.random.Generator, *, n_steps: int) -> np.ndarray:
        """Log returns of shape (n_steps, n_assets). Every random number comes from rng."""
        if not isinstance(rng, np.random.Generator):
            raise CheckFailure("C4", "sample must be handed a numpy Generator from a stated stream.",
                               type(rng).__name__, "numpy.random.Generator")
        n_steps = require_int("n_steps", n_steps, minimum=1)
        out = np.asarray(self._sample(rng, n_steps), dtype=float)
        if out.shape != (n_steps, self.n_assets):
            raise AssertionError(f"{self.name} returned {out.shape}, not {(n_steps, self.n_assets)}")
        return out

    def _sample(self, rng: np.random.Generator, n_steps: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<fitted {self.name}: {self.n_assets} asset(s)>"


UNCERTAINTY = ("fixed", "refit_per_path")


class ModelFitted(Fitted):
    """A fitted model. Parameter uncertainty is a stated setting (SPEC section 4):

    - `fixed`: every path comes from the one fit (as in Brock et al., V6).
    - `refit_per_path`: each path first simulates a dataset as long as the fitted one from the fit,
      refits it with the same settings, then simulates the path from that refit. A refit the model
      refuses makes the path fail with the refusal (it is counted, never retried). A weighted fit's
      refit uses the same row weights.

    Subclasses implement `_simulate(params, rng, n_steps)` and `_refit(values) -> params`.
    """

    def __init__(self, *, params: dict, n_fit_dates: int | None, weights: np.ndarray | None = None, **kwargs):
        super().__init__(**kwargs)
        self.params = params
        self.n_fit_dates = n_fit_dates
        self.weights = weights  # The fit's row weights; a refit per path reuses them on its simulated rows.
        if self.settings.get("parameter_uncertainty") == "refit_per_path" and not n_fit_dates:
            raise FitRefused("bad_setting", "refit_per_path needs a fit to data; a directly stated model has "
                             "no data length to refit on.", "direct", "parameter_uncertainty='fixed'")

    def _sample(self, rng: np.random.Generator, n_steps: int) -> np.ndarray:
        params = self.params
        if self.settings["parameter_uncertainty"] == "refit_per_path":
            params = self._refit(self._simulate(params, rng, self.n_fit_dates))
        return self._simulate(params, rng, n_steps)

    def _simulate(self, params: dict, rng: np.random.Generator, n_steps: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _refit(self, values: np.ndarray) -> dict:  # pragma: no cover
        raise NotImplementedError


def uncertainty_text(settings: dict) -> str:
    if settings["parameter_uncertainty"] == "fixed":
        return "parameters fixed at one fit (their estimation error is not in the paths)"
    return "parameters refitted per path on a parametric bootstrap of the fitted length"


def _one_path(fitted: Fitted, master_seed: int, namespace: str, n_steps: int, k: int) -> np.ndarray:
    return fitted.sample(stream(master_seed, namespace, k), n_steps=n_steps)


def sample_paths(fitted: Fitted, *, master_seed: int, namespace: str, n_paths: int, n_steps: int,
                 workers: int) -> np.ndarray:
    """(n_paths, n_steps, n_assets). Path k uses mc_standard's stream k, so any worker count gives the same paths."""
    n_paths = require_int("n_paths", n_paths, minimum=1)
    workers = require_int("workers", workers, minimum=1)
    job = partial(_one_path, fitted, master_seed, namespace, n_steps)
    if workers == 1:
        return np.stack([job(k) for k in range(n_paths)])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(pool.map(job, range(n_paths), chunksize=max(1, n_paths // (workers * 4)))))


def to_prices(log_returns: np.ndarray, *, start: float) -> np.ndarray:
    """Prices from log returns: start, then start * exp(cumsum). The start is stated, never assumed."""
    start = require_positive("start", start)
    r = np.asarray(log_returns, dtype=float)
    first = np.full((1, *r.shape[1:]), start)
    return np.concatenate([first, start * np.exp(np.cumsum(r, axis=0))], axis=0)


def as_rows(values: np.ndarray) -> np.ndarray:
    """A 1-D series as one column, a 2-D array unchanged."""
    array = np.asarray(values, dtype=float)
    return array.reshape(-1, 1) if array.ndim == 1 else array
