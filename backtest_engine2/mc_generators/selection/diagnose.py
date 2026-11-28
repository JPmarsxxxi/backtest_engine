"""Feature tests on TRAIN data (selection/SPEC.md S11).

A feature is present only if its stated test rejects "absent" at 5% AND its measured size is at least the
record's threshold strength for that feature (S12). Thresholds are passed in from the record
(`eligibility.thresholds`); with no measured threshold the feature reads "undecided" with both numbers.

Every test returns the statistic, p-value, magnitude, threshold, significant / present and its source.

Several series (BUILD_LOG B1, approved by the user 2026-11-15): one-series tests (fat tails, clustering, regimes,
long memory) run on each asset of a price-path spec, and on the per-date cross-sectional mean of a panel (as
A2's sub-rule). A feature is significant if the smallest p-value passes the Sidak bar 1 - 0.95^(1/m) over the
m series; its magnitude is the largest over the series (the most severe, so eligibility is judged there).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from scipy import stats

from mc_standard import stream

from ..base import FitRefused, prepare
from ..fitting import NU_GRID, dcc_loglik

ALPHA = 0.05            # source: selection/SPEC.md S11 (5%).
ARCH_LAGS = 5           # source: user decision V4 (Engle 2002 sec. 7 uses five lags); test form Engle 1982 sec. 8.
FEATURES = ("fat_tails", "clustering", "regimes", "moving_correlation", "long_memory", "slow_signal",
            "linked_assets", "few_assets")
SEQUENTIAL_H = 10       # source: SPEC S7; Besag & Clifford 1991 sec. 2 ("h = 10 or 20 will be adequate").


@dataclass
class FeatureTest:
    feature: str
    status: str                      # tested | refused | waiting_on_source | not_applicable
    source: str
    magnitude_name: str
    statistic: float | None = None
    p_value: float | None = None
    magnitude: float | None = None
    threshold: float | None = None
    significant: bool | None = None
    present: bool | None = None
    reason: str = ""
    detail: dict = field(default_factory=dict)

    def decide(self, threshold: float | None, *, larger_is_stronger: bool = True) -> "FeatureTest":
        """S11: present = significant at 5% and magnitude at least the record threshold."""
        self.threshold = threshold
        if self.status != "tested" or self.significant is None:
            self.present = False if self.status == "not_applicable" else None
        elif not self.significant:
            self.present = False
        elif threshold is None:
            self.present = None
            self.reason = (self.reason + " " if self.reason else "") + \
                "significant, but the record has no measured threshold for this feature yet"
        else:
            self.present = bool(self.magnitude >= threshold if larger_is_stronger else self.magnitude <= threshold)
            if not self.present:
                tested = "measured" if self.p_value is None else f"significant (p = {self.p_value:.3g})"
                side = "<" if larger_is_stronger else ">"
                self.reason = (f"{tested} but short of the record threshold: "
                               f"{self.magnitude_name} {self.magnitude:.4g} {side} {threshold:.4g} (edge case 11)")
        return self

    def to_dict(self) -> dict:
        return _jsonable(asdict(self))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sidak(p_values: list[float]) -> float:
    """Smallest p-value, Sidak-adjusted over the series tested: 1 - (1 - min p)^m."""
    m = len(p_values)
    return float(1 - (1 - min(p_values)) ** m)


def sequential_cap(h: int, alpha: float) -> int:
    """SPEC S7: m_max = ceil(h / alpha) - 1, so a p-value at or below alpha can be resolved (h / (m_max + 1) <= alpha
    needs m_max + 1 >= h / alpha)."""
    return int(math.ceil(h / alpha - 1e-9)) - 1


def run_sequential(draw: Callable, observed: float, *, namespace: str, master_seed: int, alpha: float) -> dict:
    """Besag & Clifford 1991 closed sequential p-value (mc_standard.sequential_pvalue), h = 10, cap from S7.
    Draw k uses mc_standard stream (master_seed, namespace, k)."""
    from mc_standard import sequential_pvalue
    cap = sequential_cap(SEQUENTIAL_H, alpha)
    est = sequential_pvalue(draw, observed, h=SEQUENTIAL_H, max_draws=cap,
                            rng_stream=lambda k: stream(master_seed, namespace, k))
    return {"p_value": est.value, "se": est.se, "draws": est.n, "h": SEQUENTIAL_H, "cap": cap,
            "stop": est.method, "namespace": namespace}


@dataclass(frozen=True)
class TrainData:
    """TRAIN rows for the tests. `kind` is 'price_path' (columns are instruments' log returns) or 'panel'
    (columns are stocks). `signal` is the frozen signal's weights or scores on the same rows (or None)."""
    returns: np.ndarray
    dates: tuple
    learning_window: tuple
    sealed_dates: tuple
    kind: str
    signal: np.ndarray | None = None
    hold_rows: int | None = None
    nw_lag: int | None = None

    def fit_args(self, n_rows: int | None = None) -> dict:
        dates = list(self.dates) if n_rows is None else list(self.dates)[:n_rows]
        return {"weights": None, "dates": dates, "learning_window": list(self.learning_window),
                "sealed_dates": list(self.sealed_dates)}

    def series(self) -> list[tuple[str, np.ndarray]]:
        """The one-series inputs (B1): each asset of a price path, the cross-sectional mean of a panel. A series that
        never changes is left out: it has no time-series feature to test (a panel of bucketed answers with fixed
        shares on every date has the same cross-sectional mean every date)."""
        if self.kind == "panel":
            out = [("cross_sectional_mean", self.returns.mean(axis=1))]
        else:
            out = [(f"asset_{i}", self.returns[:, i]) for i in range(self.returns.shape[1])]
        return [(n, x) for n, x in out if np.ptp(x) > 0]


def train_data(returns, *, dates, learning_window, sealed_dates, kind: str, signal=None, hold_rows=None,
               nw_lag=None) -> TrainData:
    """Checked input: the same checks as every fit (Q6 sealed dates, B3 window, finite values)."""
    if kind not in ("price_path", "panel"):
        raise FitRefused("bad_setting", "kind must be 'price_path' or 'panel'.", kind, ["price_path", "panel"])
    data = prepare(returns, dates=dates, learning_window=learning_window, sealed_dates=sealed_dates, min_dates=50)
    sig = None
    if signal is not None:
        sig = np.asarray(signal, dtype=float)
        sig = sig.reshape(-1, 1) if sig.ndim == 1 else sig
        if sig.shape[0] != data.values.shape[0]:
            raise FitRefused("input_shape", "The signal needs one row per return row.", sig.shape, data.values.shape)
    return TrainData(data.values, data.dates, data.learning_window, tuple(sealed_dates), kind, sig, hold_rows,
                     nw_lag)


# ------------------------------------------------------------------------------------------ fat tails
def fat_tails(data: TrainData) -> FeatureTest:
    """source: Lange, Little, Taylor 1989 (profile likelihood for nu, sec. 3; t law App. A); SPEC S11: the
    student_t fit is not refused `not_identified` and nu's profile interval lies below the grid top. The p-value
    is the profile LR of nu-hat against the grid top (nu = 400, practically normal), chi-square(1), which is the
    same cut that sets the 95% profile interval. Magnitude: the tail index 1/nu."""
    from ..heavy import StudentT
    out = FeatureTest("fat_tails", "tested", "Lange et al. 1989 profile likelihood; SPEC S11", "tail index 1/nu")
    p_values, mags, rows = [], [], {}
    for name, x in data.series():
        try:
            rec = StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed").fit(
                x, **data.fit_args()).fit_record
            prof = rec["nu_profile"]
            lr = max(0.0, 2 * (prof["loglik_max"] - prof["loglik"][-1]))
            p = float(stats.chi2.sf(lr, 1))
            rows[name] = {"nu": rec["nu"], "profile_interval_95": prof["profile_interval_95"], "lr": lr, "p": p}
            p_values.append(p)
            mags.append(1 / rec["nu"])
        except FitRefused as refused:
            rows[name] = {"refused": refused.code, "found": repr(refused.found)}
            if refused.code == "not_identified":   # No interior maximum below the grid top: no fat tails seen.
                p_values.append(1.0)
                mags.append(0.0)
            elif refused.code == "constraint":     # Largest at the nu > 2 limit: heavier than any finite variance.
                p_values.append(0.0)
                mags.append(1 / NU_GRID[0])
            else:
                return FeatureTest("fat_tails", "refused", out.source, out.magnitude_name, reason=str(refused),
                                   detail=rows)
    out.p_value, out.magnitude, out.detail = sidak(p_values), float(max(mags)), rows
    out.statistic = float(max(r.get("lr", 0.0) for r in rows.values()))
    out.significant = out.p_value <= ALPHA
    return out


# ------------------------------------------------------------------------------------------ clustering
def arch_lm(e: np.ndarray, lags: int) -> dict:
    """source: Engle 1982 sec. 8: regress e_t^2 on a constant and q lags of e^2; T R^2 is chi-square(q) under
    no ARCH. e are the residuals of the mean (here the demeaned returns). Magnitude: R^2 of that regression."""
    e2 = (e - e.mean()) ** 2
    y = e2[lags:]
    x = np.column_stack([np.ones(y.size)] + [e2[lags - j:-j] for j in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    r2 = float(1 - resid @ resid / np.sum((y - y.mean()) ** 2))
    lm = y.size * r2
    return {"lm": lm, "r2": r2, "rows": int(y.size), "lags": lags, "p": float(stats.chi2.sf(lm, lags))}


def clustering(data: TrainData) -> FeatureTest:
    """source: Engle 1982 sec. 8 (LM test, q = 5 by V4); SPEC S11: and the garch fit is not refused (S15)."""
    from ..garch import Garch
    out = FeatureTest("clustering", "tested", "Engle 1982 sec. 8 ARCH LM, q = 5 (V4); garch fit not refused",
                      "R^2 of the ARCH LM regression")
    p_values, mags, rows, refusals = [], [], {}, {}
    for name, x in data.series():
        row = arch_lm(x, ARCH_LAGS)
        try:  # Settings: A5 / A4 fixed values (constant mean, no asymmetry, normal, last_fitted, burn-in 0).
            Garch(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None, start="last_fitted",
                  burn_in=0, parameter_uncertainty="fixed").fit(x, **data.fit_args())
        except FitRefused as refused:
            refusals[name] = refused.to_dict()
        rows[name] = row
        p_values.append(row["p"])
        mags.append(row["r2"])
    out.p_value, out.magnitude, out.statistic = sidak(p_values), float(max(mags)), float(max(r["lm"] for r in
                                                                                           rows.values()))
    out.detail = {"series": rows, "garch_refusals": refusals}
    out.significant = out.p_value <= ALPHA
    if refusals and out.significant:
        out.significant = False
        out.reason = ("ARCH LM rejects, but the garch fit is refused on TRAIN, so clustering is not identified "
                      "(S15); the refusal is in detail")
    return out


# ------------------------------------------------------------------------------------------ regimes
def _one_state_loglik(x: np.ndarray) -> float:
    var = float(np.mean((x - x.mean()) ** 2))
    return -0.5 * x.size * (math.log(2 * math.pi * var) + 1)


def regime_lr(x: np.ndarray, seed: int) -> dict:
    """LR of two normal states against one (Ryden et al. 1998 sec. 4.2). Both maxima come from the repo's
    Baum-Welch (A5 settings) and the i.i.d. normal MLE, with no edge refusal, so the statistic exists on every
    bootstrap sample (a two-state fit on one-state data often lands on an edge)."""
    from ..regime import _hmm
    fit = _hmm().fit(np.ascontiguousarray(x), n_components=2, n_init=5, max_iter=2000, tol=1e-8, seed=int(seed),
                     persistent=False)
    var = np.asarray(fit["var"], dtype=float)
    return {"lr": max(0.0, 2 * (float(fit["ll"]) - _one_state_loglik(x))),
            "sd_ratio": float(np.sqrt(var.max() / var.min()))}


def regimes(data: TrainData, *, master_seed: int) -> FeatureTest:
    """source: Ryden, Terasvirta, Asbrink 1998 sec. 4.2 (parametric bootstrap of the LR, p = (k+1)/(K+1); here
    K by the sequential stop, V1; bootstrap length m = n, V2). Magnitude: sd ratio of the two fitted states."""
    out = FeatureTest("regimes", "tested", "Ryden et al. 1998 sec. 4.2 bootstrap LR, 1 vs 2 states; V1, V2",
                      "sd ratio of the two states")
    rows, mags = {}, []
    for name, x in data.series():
        seed = int(stream(master_seed, f"diagnose/regimes/{name}/start_seed", 0).integers(0, 2**31 - 1))
        rows[name] = regime_lr(x, seed)
        mags.append(rows[name]["sd_ratio"])
    out.magnitude, out.statistic, out.detail = float(max(mags)), float(max(r["lr"] for r in rows.values())), rows
    p_values = []
    for name, x in data.series():
        mu, sd = float(x.mean()), float(np.sqrt(np.mean((x - x.mean()) ** 2)))

        def draw(rng, mu=mu, sd=sd, n=x.size):
            sim = mu + sd * rng.standard_normal(n)
            return regime_lr(sim, int(rng.integers(0, 2**31 - 1)))["lr"]
        est = run_sequential(draw, rows[name]["lr"], namespace=f"diagnose/regimes/{name}",
                             master_seed=master_seed, alpha=ALPHA)
        rows[name]["sequential"] = est
        p_values.append(est["p_value"])
    out.p_value = sidak(p_values)
    out.significant = out.p_value <= ALPHA
    return out


# ------------------------------------------------------------------------------------------ moving correlation
def correlation_lr(eps: np.ndarray, s: np.ndarray) -> dict:
    """LR of DCC(1,1) against constant correlation R = S on the same standardized residuals (Engle 2002 eq. 29
    at (a, b) against at a = b = 0). A maximum on an edge still gives the constrained LR (it is then near 0)."""
    from ..dcc import _second_step
    try:
        step = _second_step(eps, s)
        a, b, on_edge = step["a"], step["b"], False
    except FitRefused as refused:
        if refused.code != "constraint":
            raise
        a, b, on_edge = refused.found["a"], refused.found["b"], True
    ll_dcc, ok = dcc_loglik(eps, s, a, b)
    ll_ccc, _ = dcc_loglik(eps, s, 0.0, 0.0)
    lr = max(0.0, 2 * (float(ll_dcc.sum()) - float(ll_ccc.sum()))) if ok else 0.0
    return {"lr": lr, "a": a, "b": b, "a_on_edge": on_edge}


def moving_correlation(data: TrainData, *, master_seed: int, with_p_value: bool = True) -> FeatureTest:
    """source: Engle 2002 (DCC, eqs. 23, 29); SPEC S11: the dcc fit not refused with a on its edge, and LR of DCC
    against constant correlation; reference distribution V3: parametric bootstrap from the fitted constant-
    correlation model (per-asset GARCH + constant R), refits of both, sequential stop (V1). Magnitude: DCC a."""
    from .. import garch as G
    from ..dcc import Dcc
    out = FeatureTest("moving_correlation", "tested", "Engle 2002 eqs. 23, 29; bootstrap LR (V3, V1)", "DCC a")
    if data.returns.shape[1] < 2 or data.kind == "panel":
        return FeatureTest("moving_correlation", "not_applicable", out.source, out.magnitude_name,
                           reason="needs two or more instruments' returns (a panel is tested for linked assets)")
    settings = dict(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None, start="last_fitted",
                    burn_in=0, parameter_uncertainty="fixed")
    try:
        fitted = Dcc(**settings).fit(data.returns, **data.fit_args())
        params = fitted.params
        observed = correlation_lr(params["eps"], params["s"])
        out.magnitude = float(params["a"])
    except FitRefused as refused:
        # S15: a refusal at prep is a feature test: moving correlation is not identified on TRAIN.
        out.significant, out.detail = False, {"refusal": refused.to_dict()}
        if refused.code == "constraint" and isinstance(refused.found, dict) and "a" in refused.found:
            out.magnitude, out.reason = float(refused.found["a"]), "dcc fit refused with (a, b) on an edge (S11)"
        else:
            out.reason = f"dcc fit refused on TRAIN ({refused.code}), so moving correlation is not identified (S15)"
        return out
    out.statistic, out.detail = observed["lr"], {"observed": observed}
    if not with_p_value:  # The record's magnitude calibration needs only DCC a (no bootstrap).
        return out
    fits, chol = params["fits"], np.linalg.cholesky(params["s"])
    n = data.returns.shape[0]

    def draw(rng):
        z = rng.standard_normal((n, chol.shape[0])) @ chol.T
        h0, r0 = G.start_state(fits, "unconditional")
        sim = G.garch_simulate(z, G.stack(fits, "c"), G.stack(fits, "phi"), G.stack(fits, "omega"),
                               G.stack(fits, "a_free"), G.stack(fits, "a_ind"), G.stack(fits, "beta"),
                               fits[0]["sign"], h0, r0)
        try:
            refits = G.fit_assets(sim, settings, with_errors=False)
        except FitRefused:
            return 0.0  # The per-asset step is refused: no correlation dynamics can be fitted (LR 0).
        eps = G.residual_matrix(refits)
        return correlation_lr(eps, np.corrcoef(eps, rowvar=False))["lr"]
    est = run_sequential(draw, observed["lr"], namespace="diagnose/moving_correlation", master_seed=master_seed,
                         alpha=ALPHA)
    out.detail["sequential"] = est
    out.p_value = est["p_value"]
    out.significant = out.p_value <= ALPHA
    return out


# ------------------------------------------------------------------------------------------ long memory
def log_periodogram_d(x: np.ndarray, *, m: int, trim: int) -> dict:
    """Robinson 1995 (Ann. Statist. 23(3)) log-periodogram regression, one series, J = 1 (no pooling):
    regress log I(lambda_j) on (1, -2 log lambda_j) over j = trim+1 .. m, lambda_j = 2 pi j / n, I the periodogram
    of the demeaned series (eq. 1.4); d is the slope (sec. 2; with trim = 0 this is Geweke & Porter-Hudak's d(0)
    up to the regressor, which Robinson says gives the same results). Limit: 2 m^(1/2) (d_hat - d) -> N(0, psi'(1)),
    psi'(1) = pi^2/6 (Theorem 3, Remark 3); the standard error uses the regression form of Remark 1 (eq. 3.6):
    se = sqrt(psi'(1) / sum_j (a_j - a_bar)^2), a_j = -2 log lambda_j, which is pi / sqrt(24 m) for large m.
    Test of no long memory: one-sided, d > 0 (sec. 2: 'a corresponding one-sided statistic')."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if not (isinstance(m, (int, np.integer)) and isinstance(trim, (int, np.integer)) and 0 <= trim < m - 2
            and m < n // 2):
        raise FitRefused("bad_setting", "Need 0 <= trim < m - 2 and m < n/2 frequencies.", (trim, m, n),
                         "stated m and trim")
    j = np.arange(trim + 1, m + 1)
    lam = 2 * math.pi * j / n
    w = np.fft.fft(x - x.mean())[j]
    periodogram = (w.real**2 + w.imag**2) / (2 * math.pi * n)
    if np.any(periodogram <= 0):
        raise FitRefused("not_identified", "A periodogram ordinate is zero, so its log does not exist.",
                         int(np.sum(periodogram <= 0)), "positive ordinates")
    a = -2 * np.log(lam)
    y = np.log(periodogram)
    sxx = float(np.sum((a - a.mean()) ** 2))
    d = float(np.sum((a - a.mean()) * (y - y.mean())) / sxx)
    se = math.sqrt(math.pi**2 / 6 / sxx)
    return {"d": d, "se": se, "t": d / se, "p_one_sided": float(stats.norm.sf(d / se)), "m": int(m),
            "trim": int(trim), "frequencies": int(j.size)}


def long_memory(data: TrainData) -> FeatureTest:
    """source: Robinson 1995 (log-periodogram regression, `log_periodogram_d`) on |returns|, d > 0 at 5% one-sided
    (SPEC S11). Bandwidth m = floor(sqrt(n)), no trimming (user decision L1, 2026-11-16: Robinson gives no number;
    on made-up white noise this rejected 3.7% at n = 1000). Several series: B1 (per asset, or the panel's
    cross-sectional mean; Sidak; the largest d). Magnitude: d."""
    out = FeatureTest("long_memory", "tested", "Robinson 1995 log-periodogram d of |returns|; m = floor(sqrt(n)), "
                      "no trimming (L1)", "memory parameter d of |returns|")
    rows, p_values = {}, []
    for name, x in data.series():
        m = int(math.isqrt(x.size))
        try:
            rows[name] = log_periodogram_d(np.abs(x), m=m, trim=0)
        except FitRefused as refused:
            rows[name] = {"refused": refused.code, "found": repr(refused.found)}
            continue
        p_values.append(rows[name]["p_one_sided"])
    out.detail = rows
    measured = [r for r in rows.values() if "d" in r]
    if not measured:
        out.status, out.reason = "refused", "the estimator could not be computed on any series"
        return out
    best = max(measured, key=lambda r: r["d"])
    out.magnitude, out.statistic = float(best["d"]), float(best["t"])
    out.p_value = sidak(p_values)
    out.significant = out.p_value <= ALPHA
    return out


# ------------------------------------------------------------------------------------------ slow signal
def slow_signal(data: TrainData) -> FeatureTest:
    """source: SPEC S11 (autocorrelation of the signal at the hold horizon, Newey-West tested) and V5 (lag h for
    price specs, the spec's nw_lag for score specs). Per asset the signal is standardized; the per-date mean of
    z_t z_(t-h) across assets is a series whose mean is the pooled autocorrelation at lag h; its Newey-West
    (Bartlett) t comes from signal_eval.metrics.pooled_nw (reused by import). One-sided: slow = positive."""
    from signal_eval.metrics import pooled_nw
    out = FeatureTest("slow_signal", "tested", "Newey-West (Bartlett) t of the lag-h autocorrelation; V5",
                      "autocorrelation of the signal at the hold horizon")
    if data.signal is None:
        return FeatureTest("slow_signal", "not_applicable", out.source, out.magnitude_name,
                           reason="no frozen signal given")
    if data.hold_rows is None or data.nw_lag is None:
        from mc_standard import CheckFailure
        raise CheckFailure("Q7", "hold_rows and nw_lag must be stated for the slow-signal test.",
                           {"hold_rows": data.hold_rows, "nw_lag": data.nw_lag}, "stated values")
    h = int(data.hold_rows)
    s = data.signal
    sd = s.std(axis=0)
    keep = sd > 0
    if not keep.any() or s.shape[0] <= h + 10:
        return FeatureTest("slow_signal", "not_applicable", out.source, out.magnitude_name,
                           reason="the signal does not vary, or there are too few rows for the lag")
    z = (s[:, keep] - s[:, keep].mean(axis=0)) / sd[keep]
    x = np.mean(z[h:] * z[:-h], axis=1)
    nw = pooled_nw(x, np.arange(x.size), int(data.nw_lag), 1)
    out.statistic, out.magnitude = float(nw["t"]), float(nw["mean"])
    out.p_value = float(stats.norm.sf(nw["t"]))
    out.significant = out.p_value <= ALPHA
    out.detail = {"hold_rows": h, "nw_lag": int(data.nw_lag), "n_eff": nw["n_eff"], "se": nw["se"]}
    return out


# ------------------------------------------------------------------------------------------ linked assets
def mean_squared_correlation(x: np.ndarray) -> float:
    """Mean squared pairwise correlation (user decision B3, replacing S11's plain mean: pairs linked in opposite
    directions cancel in a plain mean, so the record's own linked family read about 0)."""
    c = np.corrcoef(x, rowvar=False)
    upper = c[np.triu_indices(c.shape[0], 1)]
    return float(np.mean(upper**2))


def circular_shift(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column moved by its own random offset, wrapping round (V6): keeps each series' own memory, breaks
    only same-date links."""
    n = x.shape[0]
    offsets = rng.integers(0, n, x.shape[1])
    return np.column_stack([np.roll(x[:, j], offsets[j]) for j in range(x.shape[1])])


def linked_assets(data: TrainData, *, master_seed: int) -> FeatureTest:
    """source: SPEC S11 with the user's changes: statistic mean squared pairwise correlation (B3), circular-shift
    reference (V6), sequential stop (V1). Magnitude: the same mean squared correlation."""
    out = FeatureTest("linked_assets", "tested", "mean squared pairwise correlation (B3); circular-shift test (V6, V1)",
                      "mean squared pairwise correlation")
    x = data.returns
    if x.shape[1] < 2:
        return FeatureTest("linked_assets", "not_applicable", out.source, out.magnitude_name,
                           reason="one instrument")
    observed = mean_squared_correlation(x)
    out.statistic, out.magnitude = observed, observed
    est = run_sequential(lambda rng: mean_squared_correlation(circular_shift(x, rng)), observed,
                         namespace="diagnose/linked_assets", master_seed=master_seed, alpha=ALPHA)
    out.p_value, out.detail = est["p_value"], {"sequential": est}
    out.significant = out.p_value <= ALPHA
    return out


# ------------------------------------------------------------------------------------------ few assets
def few_assets(data: TrainData) -> FeatureTest:
    """SPEC S11: a count, no test; present when at most the record's few-assets size. One instrument on a price path
    is the record's tidy shape (mc_standard's tidy price path is one series; its few-assets family is several assets
    at once), so the feature does not apply there."""
    n = int(data.returns.shape[1])
    if n == 1 and data.kind == "price_path":
        return FeatureTest("few_assets", "not_applicable", "count (SPEC S11)", "number of instruments or stocks",
                           statistic=1.0, magnitude=1.0,
                           reason="one instrument: the record's tidy price path is one series, so tidy decides")
    return FeatureTest("few_assets", "tested", "count (SPEC S11)", "number of instruments or stocks",
                       statistic=float(n), magnitude=float(n), significant=True)


# ------------------------------------------------------------------------------------------ all of them
SERIES_TESTS = ("fat_tails", "clustering", "regimes", "long_memory")   # the tests that read data.series()


def diagnose(data: TrainData, *, thresholds: dict[str, float | None], master_seed: int) -> dict:
    """Run every S11 test. `thresholds` maps each feature to the record's threshold (None when not measured)."""
    tests: dict[str, Callable[[], FeatureTest]] = {
        "fat_tails": lambda: fat_tails(data),
        "clustering": lambda: clustering(data),
        "regimes": lambda: regimes(data, master_seed=master_seed),
        "moving_correlation": lambda: moving_correlation(data, master_seed=master_seed),
        "long_memory": lambda: long_memory(data),
        "slow_signal": lambda: slow_signal(data),
        "linked_assets": lambda: linked_assets(data, master_seed=master_seed),
        "few_assets": lambda: few_assets(data),
    }
    results = {}
    constant = not data.series()
    for name, run in tests.items():
        if constant and name in SERIES_TESTS:
            result = FeatureTest(name, "not_applicable", "SPEC S11 (B1 series)", "-",
                                 reason="no series varies (e.g. a panel's cross-sectional mean of bucketed answers is "
                                        "the same every date): no time-series feature to test")
            result.decide(thresholds.get(name), larger_is_stronger=name != "few_assets")
            results[name] = result.to_dict()
            continue
        result = run()
        result.decide(thresholds.get(name), larger_is_stronger=name != "few_assets")
        results[name] = result.to_dict()
    return {"alpha": ALPHA, "kind": data.kind, "rows": int(data.returns.shape[0]),
            "assets": int(data.returns.shape[1]), "first_date": data.dates[0], "last_date": data.dates[-1],
            "multiple_series_rule": "B1: per asset (price path) or cross-sectional mean (panel), Sidak over series, "
                                    "largest magnitude", "features": results}
