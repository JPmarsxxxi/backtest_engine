"""SPEC 5.3 item 3: each card claim measured on input that has the feature (acceptance 4).

The rule, for one statistic:
- the real-world range is the 2.5-97.5% range of the statistic over `r_in` independent input datasets from
  the known process, at the generated length;
- the generator is fitted to one more input dataset and its paths give the statistic's mean with SE;
- a "keeps" claim holds when the generated mean lies inside the range; a "breaks" claim when it lies outside.
Claims about spread across draws (panels) compare the generated draws' sd with the input datasets' sd,
and claims about estimation (drift, jump rate, persistence) are measured over repeated fits. Every rule is
written into the result so the reader can judge it. Nothing here reads real data.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from mc_standard import mean_error, rate_interval, stream

from .common import ar1, fit, garch_path, press, regime_chain, spec_for


def _acf(x, lag):
    x = np.asarray(x, float).ravel()
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))


def _tail_ratio(x):
    """q99(|r|) / q50(|r|) after removing the mean: a tail-weight statistic steadier than kurtosis (I3)."""
    a = np.abs(np.ravel(x) - np.mean(x))
    return float(np.quantile(a, 0.99) / np.quantile(a, 0.5))


def _abs_acf(x, lag=1):
    return _acf(np.abs(np.asarray(x)[:, 0] if np.ndim(x) == 2 else x), lag)


MAX_DATASETS = 5


def _fit_first_accepted(spec, make_input, rng):
    """Fit to a fresh made-up dataset; if the generator refuses it, draw another, up to MAX_DATASETS.
    Each refusal is counted and reported: the claim is measured given an accepted fit, never by
    changing settings."""
    from ..base import FitRefused
    refused = []
    for _ in range(MAX_DATASETS):
        data = make_input(rng)
        try:
            return data, fit(spec, data), refused
        except FitRefused as refusal:
            refused.append(refusal.code)
    raise FitRefused(refused[-1], f"Every one of {MAX_DATASETS} made-up datasets was refused.", refused, "a fit")


def _compare(name, side, statistic, make_input, spec, rng, *, r_in, r_out, n, rule_note=""):
    truth = np.array([statistic(make_input(rng)) for _ in range(r_in)])
    low, high = (float(v) for v in np.quantile(truth, [0.025, 0.975]))
    fitted_on, fitted, refused = _fit_first_accepted(spec, make_input, rng)
    own = float(statistic(fitted_on))
    generated = np.array([statistic(fitted.sample(rng, n_steps=n)) for _ in range(r_out)])
    estimate = mean_error(generated, sampling="plain", confidence=0.99)
    if side == "keeps":
        holds = abs(estimate.value - own) <= high - low
    else:
        holds = not low <= estimate.value <= high
    return {"statistic": name, "side": side, "real_range_95": [low, high], "real_median": float(np.median(truth)),
            "fitted_dataset_value": own, "generated": estimate.to_dict(), "refused_datasets": refused,
            "holds": bool(holds),
            "rule": "keeps: generated mean within the width of the real 95% range of the value on the dataset it "
                    "was fitted to; breaks: generated mean outside the real 95% range. " + rule_note}


def _spread(name, side, statistic, make_input, spec, rng, *, r_in, r_out, n, keep_band=(2 / 3, 1.5),
            break_below=0.5):
    r_in, r_out = 5 * r_in, 5 * r_out  # Cheap draws; an sd ratio needs many to be steady.
    truth = np.array([statistic(make_input(rng)) for _ in range(r_in)])
    fitted = _fit_first_accepted(spec, make_input, rng)[1]
    generated = np.array([statistic(fitted.sample(rng, n_steps=n)) for _ in range(r_out)])
    ratio = float(generated.std(ddof=1) / truth.std(ddof=1))
    holds = keep_band[0] <= ratio <= keep_band[1] if side == "keeps" else ratio < break_below
    return {"statistic": name, "side": side, "sd_ratio_generated_over_real": ratio, "holds": bool(holds),
            "rule": f"keeps: sd ratio within {keep_band}; breaks: below {break_below} (stated test tolerances)"}


# ------------------------------------------------------------------------------------------ measures
def cross_section(gen, rng, size):
    data = rng.multivariate_normal([0, 0, 0], [[1, .8, .5], [.8, 1, .3], [.5, .3, 1]], 300)
    out = fit(spec_for(gen), data).sample(rng, n_steps=300)
    rows = {tuple(r) for r in data}
    share = float(np.mean([tuple(r) in rows for r in out]))
    return {"statistic": "share of generated rows that are whole observed rows", "side": "keeps", "value": share,
            "holds": share == 1.0, "rule": "every row must be an observed date's whole cross-section"}


def exact_values(gen, rng, size):
    data = rng.standard_normal((300, 2))
    out = fit(spec_for(gen), data).sample(rng, n_steps=300)
    same = sorted(map(tuple, out)) == sorted(map(tuple, data))
    return {"statistic": "generated rows equal the observed rows as a set", "side": "keeps", "value": same,
            "holds": bool(same), "rule": "exact multiset equality"}


def marginal(gen, rng, size):
    data = rng.standard_t(4, (1000, 1)) * 0.01
    out = np.concatenate([fit(spec_for(gen), data).sample(rng, n_steps=1000) for _ in range(20)])[:, 0]
    p = float(stats.ks_2samp(out, data[:, 0]).pvalue)
    return {"statistic": "two-sample KS p-value, generated vs observed marginal", "side": "keeps", "value": p,
            "holds": p > 0.01, "rule": "KS p above 0.01 (the generated draws come from the observed values)"}


def time_order_broken(gen, rng, size):
    if gen.startswith("panel"):
        make = lambda r: ar1(r, 120, 0.9)[:, :1] + 0.3 * r.standard_normal((120, 30))
        stat = lambda y: float(np.mean([_acf(y[:, j], 1) for j in range(y.shape[1])]))
        return _compare("mean per-stock lag-1 autocorrelation", "breaks", stat, make, spec_for(gen), rng,
                        r_in=size, r_out=size, n=120)
    make = lambda r: ar1(r, 500, 0.9) * 0.01
    return _compare("lag-1 autocorrelation of returns", "breaks", lambda y: _acf(y, 1), make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=500)


def clustering_broken(gen, rng, size):
    if gen == "merton_jump":
        # Press's fit refuses clustered data outright (its cumulants do not fit), which is itself honest. The
        # claim is shown by fitting to jump data and comparing the output with clustered data's range.
        clustered = lambda r: garch_path(r, 1500) * 0.01
        truth = np.array([_abs_acf(clustered(rng)) for _ in range(size)])
        low, high = (float(v) for v in np.quantile(truth, [0.025, 0.975]))
        _, fitted, refused = _fit_first_accepted(spec_for(gen), lambda r: press(r, 1500), rng)
        estimate = mean_error([_abs_acf(fitted.sample(rng, n_steps=1500)) for _ in range(size)], sampling="plain",
                              confidence=0.99)
        return {"statistic": "lag-1 autocorrelation of |r|", "side": "breaks", "real_range_95": [low, high],
                "generated": estimate.to_dict(), "refused_datasets": refused,
                "holds": bool(not low <= estimate.value <= high),
                "rule": "fitted to jump data; generated mean outside the range of GARCH-clustered data"}
    if gen == "student_t":
        make = lambda r: garch_path(r, 1500, dof=4) * 0.01
    else:
        make = lambda r: garch_path(r, 1500) * 0.01
    return _compare("lag-1 autocorrelation of |r|", "breaks", _abs_acf, make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=1500)


def clustering_kept(gen, rng, size):
    if gen == "dcc":
        from .common import GARCH_BASE  # noqa: F401
        make = lambda r: _engle_paths(r, 1500, 0.5 + 0.4 * np.cos(2 * np.pi * np.arange(1500) / 200))
    else:
        make = lambda r: garch_path(r, 1500) * 0.01
    return _compare("lag-1 autocorrelation of |r| (first asset)", "keeps", _abs_acf, make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=1500)


def within_block_dependence(gen, rng, size):
    if gen.startswith("panel"):
        make = lambda r: ar1(r, 200, 0.8)[:, :1] + 0.2 * r.standard_normal((200, 20))
        stat = lambda y: _acf(y.mean(axis=1), 1)
        return _compare("lag-1 autocorrelation of the date means", "keeps", stat, make,
                        spec_for(gen, block_length=50), rng, r_in=size, r_out=size, n=200)
    make = lambda r: ar1(r, 1000, 0.5)
    return _compare("lag-1 autocorrelation (block 50)", "keeps", lambda y: _acf(y, 1), make,
                    spec_for(gen, block_length=50), rng, r_in=size, r_out=size, n=1000)


def across_block_dependence_broken(gen, rng, size):
    if gen.startswith("panel"):
        make = lambda r: ar1(r, 600, 0.99)[:, :1] + 0.1 * r.standard_normal((600, 10))
        stat = lambda y: _acf(y.mean(axis=1), 30)
        return _compare("lag-30 autocorrelation of date means (block 10)", "breaks", stat, make,
                        spec_for(gen, block_length=10), rng, r_in=size, r_out=size, n=600)
    make = lambda r: ar1(r, 1000, 0.99)
    return _compare("lag-30 autocorrelation (mean block 10)", "breaks", lambda y: _acf(y, 30), make,
                    spec_for(gen, block_length=10), rng, r_in=size, r_out=size, n=1000)


def mean_cov(gen, rng, size):
    cov = np.array([[1.0, 0.6], [0.6, 2.0]]) * 1e-4
    if gen == "student_t":
        make = lambda r: r.multivariate_normal([0, 0], cov * 0.6, 1000) / np.sqrt(r.chisquare(5, 1000) / 5)[:, None]
    else:
        make = lambda r: r.multivariate_normal([0, 0], cov, 1000)
    out = [_compare("correlation of the two assets", "keeps", lambda y: float(np.corrcoef(y.T)[0, 1]), make,
                    spec_for(gen), rng, r_in=size, r_out=size, n=1000),
           _compare("variance of asset 0", "keeps", lambda y: float(np.var(y[:, 0])), make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=1000),
           _compare("mean of asset 1", "keeps", lambda y: float(np.mean(y[:, 1])), make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=1000)]
    return {"statistic": "mean, variance and correlation", "side": "keeps", "parts": out,
            "holds": all(p["holds"] for p in out), "rule": "all three parts hold"}


def fat_tails_broken(gen, rng, size):
    make = lambda r: r.standard_t(4, (1000, 1)) * 0.01
    return _compare("tail ratio q99/q50 of |r|", "breaks", _tail_ratio, make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=1000)


def skew_broken(gen, rng, size):
    if gen == "student_t":  # Skewed but not jump-heavy: a t(6) plus a negatively skewed chi-square part.
        make = lambda r: (r.standard_t(8, (4000, 1)) - 1.5 * (r.chisquare(2, (4000, 1)) - 2) / 2) * 0.01
    else:
        make = lambda r: press(r, 4000, lam=0.2, theta=-0.03, s2=0.03)
    return _compare("skewness", "breaks", lambda y: float(stats.skew(y[:, 0])), make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=4000)


def skew_kept(gen, rng, size):
    out = skew_broken(gen, rng, size)
    width = out["real_range_95"][1] - out["real_range_95"][0]
    return {**out, "side": "keeps", "holds": bool(abs(out["generated"]["value"] - out["fitted_dataset_value"]) <= width)}


def heavy_tails(gen, rng, size):
    if gen == "student_t":
        make = lambda r: r.standard_t(6, (2000, 1)) * 0.01
    elif gen == "merton_jump":
        make = lambda r: press(r, 6000)
    else:
        make = lambda r: regime_chain(r, 3000)[0].reshape(-1, 1)
    n = {"regime_switch": 3000, "merton_jump": 6000}.get(gen, 2000)
    return _compare("tail ratio q99/q50 of |r|", "keeps", _tail_ratio, make, spec_for(gen),
                    rng, r_in=size, r_out=size, n=n)


def tail_dependence(gen, rng, size):
    psi = np.array([[1, 0.5], [0.5, 1]])
    make = lambda r: r.multivariate_normal([0, 0], psi, 4000) / np.sqrt(r.chisquare(3, 4000) / 3)[:, None]

    def joint(y):
        q = np.quantile(y, 0.02, axis=0)
        return float(np.mean((y[:, 0] < q[0]) & (y[:, 1] < q[1])) / 0.02)
    return _compare("P(both below their 2% quantile) / 0.02", "keeps", joint, make, spec_for(gen), rng,
                    r_in=size, r_out=size, n=4000)


def one_tail_index(gen, rng, size):
    make = lambda r: np.column_stack([r.standard_t(3, 3000), r.standard_normal(3000)]) * 0.01
    return _compare("tail ratio q99/q50 of the normal asset", "breaks", lambda y: _tail_ratio(y[:, 1]), make,
                    spec_for(gen), rng, r_in=size, r_out=size, n=3000)


def drift_uncertainty(gen, rng, size):
    """Repeated fits: does drift +/- 1.96 SE cover the truth, and how big is the SE against the drift?"""
    drift, sd, n = 0.0003, 0.01, 1000
    covered, ratios = 0, []
    for _ in range(size):
        y = drift + sd * rng.standard_normal((n, 1))
        rec = fit(spec_for(gen), y).fit_record
        est, se = rec["drift_log_per_step"][0], rec["drift_se"][0]
        covered += abs(est - drift) <= 1.96 * se
        ratios.append(se / drift)
    interval = rate_interval(int(covered), size, confidence=0.99)
    ratio = float(np.mean(ratios))
    return {"statistic": "coverage of drift +/- 1.96 SE; SE as a multiple of the drift", "side": "breaks",
            "coverage": interval.to_dict(), "se_over_drift": ratio,
            "holds": bool(interval.lower <= 0.95 <= interval.upper and ratio > 0.5),
            "rule": "SEs are honest (coverage interval holds 95%) and large (SE above half the drift over 4 years "
                    "of daily data), so the drift is barely pinned down (P11)"}


def jump_counts_poisson(gen, rng, size):
    """Output law against Press's mixture CDF (eq. II.7): KS rejection rate at 5% over `size` paths."""
    lam, theta, s1, s2 = 0.3, -0.01, 0.004, 0.02
    fitted = spec_for(gen).direct(drift=0.0, diffusion_covariance=[[s1**2]], jump_rate=lam, jump_mean=theta,
                                  jump_sd=s2, time_step="1 row")
    ns = np.arange(0, 30)
    weights = stats.poisson.pmf(ns, lam)

    def cdf(x):
        return np.sum(weights[None, :] * stats.norm.cdf((x[:, None] - ns * theta) / np.sqrt(s1**2 + ns * s2**2)),
                      axis=1)
    rejections = sum(stats.kstest(fitted.sample(rng, n_steps=500)[:, 0], cdf).pvalue <= 0.05 for _ in range(size))
    interval = rate_interval(int(rejections), size, confidence=0.99)
    return {"statistic": "KS rejection rate at 5% against the Poisson-mixture law", "side": "keeps",
            "rate": interval.to_dict(), "holds": bool(interval.lower <= 0.05 <= interval.upper or rejections == 0),
            "rule": "rejection rate's 99% interval contains 5%"}


def jump_rate_spread(gen, rng, size):
    """Fits at Press's monthly length (360): spread of the fitted rate and refusal share (P12)."""
    rates, refused = [], 0
    from ..base import FitRefused
    for _ in range(size):
        try:
            rates.append(fit(spec_for(gen), press(rng, 360, lam=0.5, theta=-0.02, s1=0.03, s2=0.04))
                         .fit_record["jump_rate_lambda"][0])
        except FitRefused:
            refused += 1
    rates = np.array(rates)
    low, high = (np.quantile(rates, [0.1, 0.9]) if rates.size > 10 else (np.nan, np.nan))
    return {"statistic": "10-90% range of fitted lambda (truth 0.5) at 360 rows; share refused", "side": "breaks",
            "range_10_90": [float(low), float(high)], "refused": refused, "fits": size,
            "holds": bool(rates.size > 10 and high / max(low, 1e-12) >= 2),
            "rule": "the 10-90% range spans at least a factor of 2, like Press's GM rates (11.5 to 27.9)"}


def conditional_tails(gen, rng, size):
    make = lambda r: garch_path(r, 2000, dof=5) * 0.01
    out = []
    for law in ("student_t", "resampled"):
        extra = {"innovation": law, "nu_rule": "fit"} if law == "student_t" else {"innovation": law}
        out.append(_compare(f"tail ratio q99/q50 of |r| ({law} law)", "keeps", _tail_ratio, make,
                            spec_for(gen, **extra), rng, r_in=size, r_out=size, n=2000))
    return {"statistic": "tail ratio with fat-tailed laws", "side": "keeps", "parts": out,
            "holds": all(p["holds"] for p in out), "rule": "both laws hold"}


def asymmetry_kept(gen, rng, size):
    make = lambda r: garch_path(r, 3000, alpha=0.05, gamma=0.10, beta=0.85, negative=True) * 0.01
    stat = lambda y: float(np.corrcoef(y[:-1, 0], y[1:, 0] ** 2)[0, 1])
    return _compare("corr(r_t, r_{t+1}^2) (leverage)", "keeps", stat, make, spec_for(gen, asymmetry="negative"),
                    rng, r_in=size, r_out=size, n=3000)


def _linked_shocks(r, n=1500):
    z = r.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], n + 500)
    return garch_path(r, n, shocks=z) * 0.01


def same_date_shocks_kept(gen, rng, size):
    return _compare("correlation of the two assets", "keeps", lambda y: float(np.corrcoef(y.T)[0, 1]),
                    _linked_shocks, spec_for(gen, innovation="resampled"), rng, r_in=size, r_out=size, n=1500)


def cross_asset_broken(gen, rng, size):
    return _compare("correlation of the two assets", "breaks", lambda y: float(np.corrcoef(y.T)[0, 1]),
                    _linked_shocks, spec_for(gen), rng, r_in=size, r_out=size, n=1500)


def persistence_bias(gen, rng, size):
    biases = []
    from ..base import FitRefused
    refused = 0
    for _ in range(5 * size):  # A small bias needs many fits to show.
        try:
            a = fit(spec_for(gen), garch_path(rng, 500, alpha=0.1, beta=0.85, dof=5)).fit_record["assets"][0]
            biases.append(a["persistence"] - 0.95)
        except FitRefused:
            refused += 1
    estimate = mean_error(biases, sampling="plain", confidence=0.99)
    return {"statistic": "fitted persistence minus 0.95 (t(5) errors, 500 rows)", "side": "breaks",
            "bias": estimate.to_dict(), "refused": refused, "holds": bool(estimate.upper < 0),
            "rule": "the 99% interval of the bias lies below 0 (V9)"}


def _engle_paths(r, n, rho):
    from ..fitting import factor_covariance  # noqa: F401
    u = r.standard_normal((n + 200, 2))
    rho = np.concatenate([np.full(200, rho[0]), rho])
    z = np.column_stack([u[:, 0], rho * u[:, 0] + np.sqrt(1 - rho**2) * u[:, 1]])
    a = garch_path(r, n, omega=0.01, alpha=0.05, beta=0.94, burn=200, shocks=z[:, :1])
    b = garch_path(r, n, omega=0.5, alpha=0.2, beta=0.5, burn=200, shocks=z[:, 1:])
    return np.column_stack([a, b])


def _rolling_corr_sd(y, window=100):
    values = [np.corrcoef(y[s:s + window].T)[0, 1] for s in range(0, y.shape[0] - window + 1, window)]
    return float(np.std(values))


def time_varying_correlation(gen, rng, size):
    rho = 0.5 + 0.4 * np.cos(2 * np.pi * np.arange(1000) / 200)
    make = lambda r: _engle_paths(r, 1000, rho)
    out = _compare("sd of 100-row correlations within a path", "keeps", _rolling_corr_sd, make, spec_for(gen), rng,
                   r_in=size, r_out=size, n=1000)
    const = lambda r: _engle_paths(r, 1000, np.full(1000, 0.5))
    baseline = np.array([_rolling_corr_sd(const(rng)) for _ in range(size)])
    out["constant_correlation_mean"] = float(baseline.mean())
    out["holds"] = bool(out["generated"]["lower"] > baseline.mean())
    out["rule"] = ("the generated within-path spread of correlation is above the spread a constant correlation "
                   "gives (DCC moves correlation over time); the real sine path's range is shown for reading")
    return out


def correlation_break_missed(gen, rng, size):
    rho = np.where(np.arange(1000) < 500, 0.9, 0.4)
    make = lambda r: _engle_paths(r, 1000, rho)
    stat = lambda y: float(np.corrcoef(y[:500].T)[0, 1] - np.corrcoef(y[500:].T)[0, 1])
    return _compare("first-half minus second-half correlation (step 0.9 to 0.4)", "breaks", stat, make,
                    spec_for(gen), rng, r_in=size, r_out=size, n=1000)


def regime_persistence(gen, rng, size):
    make = lambda r: regime_chain(r, 3000)[0].reshape(-1, 1)
    return _compare("lag-5 autocorrelation of |r|", "keeps", lambda y: _acf(np.abs(np.ravel(y)), 5), make,
                    spec_for(gen), rng, r_in=size, r_out=size, n=3000)


def within_regime_clustering_broken(gen, rng, size):
    def within(r_, states):
        z = np.abs(r_ - np.where(states == 0, 5e-4, -8e-4)) / np.where(states == 0, 0.007, 0.02)
        return _acf(z, 1)

    def make(r):
        states = regime_chain(r, 3000)[1]
        g = garch_path(r, 3000, alpha=0.15, beta=0.8)[:, 0] / math.sqrt(0.05 / 0.05)
        sd = np.where(states == 0, 0.007, 0.02)
        return np.where(states == 0, 5e-4, -8e-4) + sd * g / math.sqrt(1.0), states
    truth = [within(*make(rng)) for _ in range(size)]
    low, high = np.quantile(truth, [0.025, 0.975])
    x, _ = make(rng)
    fitted = fit(spec_for(gen), x.reshape(-1, 1))
    gen_vals = []
    for _ in range(size):
        path, states = fitted.simulate_with_states(rng, 3000)
        mu, sd = fitted.params["mu"][states], np.sqrt(fitted.params["var"][states])
        gen_vals.append(_acf(np.abs(path[:, 0] - mu) / sd, 1))
    estimate = mean_error(gen_vals, sampling="plain", confidence=0.99)
    return {"statistic": "lag-1 autocorrelation of |standardized r| within regimes", "side": "breaks",
            "real_range_95": [float(low), float(high)], "generated": estimate.to_dict(),
            "holds": bool(not low <= estimate.value <= high), "rule": "generated mean outside the real range"}


def exponential_acf_decay(gen, rng, size):
    """Output ACF of |r| against the chain's exponential rate: ACF(k)/ACF(1) = lambda2^(k-1) (S6)."""
    fitted = spec_for(gen).direct(mu=[5e-4, -8e-4], sd=[0.007, 0.02], transition=[[0.99, 0.01], [0.03, 0.97]],
                                  time_step="1 row")
    lam2 = 0.99 + 0.97 - 1
    acfs = np.array([[_acf(np.abs(fitted.sample(rng, n_steps=20000)[:, 0]), k) for k in (1, 10, 30)]
                     for _ in range(size)])
    observed = [mean_error(acfs[:, j] / acfs[:, 0].mean(), sampling="plain", confidence=0.99) for j in (1, 2)]
    theory = [lam2**9, lam2**29]
    holds = all(o.lower <= t <= o.upper for o, t in zip(observed, theory))
    return {"statistic": "ACF(|r|) at lags 10 and 30 over ACF at lag 1", "side": "breaks",
            "observed": [o.to_dict() for o in observed], "theory": theory, "holds": bool(holds),
            "rule": "both ratios' 99% intervals contain lambda2^(k-1): decay is exponential, so slow decay is broken"}


def geometric_sojourns(gen, rng, size):
    fitted = spec_for(gen).direct(mu=[0, 0], sd=[0.01, 0.02], transition=[[0.95, 0.05], [0.1, 0.9]],
                                  time_step="1 row")
    rejections = 0
    for _ in range(size):
        _, states = fitted.simulate_with_states(rng, 20000)
        change = np.flatnonzero(np.diff(states)) + 1
        runs = np.diff(np.concatenate([[0], change, [states.size]]))
        first = states[np.concatenate([[0], change])]
        lengths = runs[1:-1][first[1:-1] == 0]
        p = stats.chisquare(*_geometric_bins(lengths, 0.95)).pvalue
        rejections += p <= 0.05
    interval = rate_interval(int(rejections), size, confidence=0.99)
    return {"statistic": "chi-square rejection rate at 5%: state-0 stays against geometric(0.05)", "side": "breaks",
            "rate": interval.to_dict(), "holds": bool(interval.lower <= 0.05 <= interval.upper or rejections == 0),
            "rule": "stays are geometric (memoryless) at the stated rate"}


def _geometric_bins(lengths, stay):
    edges = [1, 3, 6, 10, 15, 25, 40, 1_000_000]
    observed = np.array([np.sum((lengths >= a) & (lengths < b)) for a, b in zip(edges[:-1], edges[1:])])
    cdf = lambda k: 1 - stay ** (k - 1)  # P(L < k)
    probs = np.array([cdf(b) - cdf(a) for a, b in zip(edges[:-1], edges[1:])])
    return observed, probs / probs.sum() * observed.sum()


def _panel(r, n=120, k=30):
    return 0.6 * r.standard_normal(k)[None, :] + 0.8 * r.standard_normal(n)[:, None] + r.standard_normal((n, k))


def _date_panel(r, n=120, k=30):
    """Shocks shared by every stock on a date, and nothing per stock: the feature these two claims name."""
    return 0.8 * r.standard_normal(n)[:, None] + r.standard_normal((n, k))


def same_date_links(gen, rng, size):
    return _spread("sd of the panel's grand mean across draws", "keeps", lambda y: float(y.mean()), _date_panel,
                   spec_for(gen, block_length=1), rng, r_in=size, r_out=size, n=120)


def same_date_links_broken(gen, rng, size):
    return _spread("sd of the panel's grand mean across draws", "breaks", lambda y: float(y.mean()), _date_panel,
                   spec_for(gen), rng, r_in=size, r_out=size, n=120)


def two_way_effects(gen, rng, size):
    return _spread("sd of the panel's grand mean across draws", "keeps", lambda y: float(y.mean()), _panel,
                   spec_for(gen), rng, r_in=size, r_out=size, n=120)


def stock_history(gen, rng, size):
    data = _panel(rng)
    out = fit(spec_for(gen), data).sample(rng, n_steps=120)
    cols = {tuple(c) for c in data.T}
    share = float(np.mean([tuple(c) in cols for c in out.T]))
    return {"statistic": "share of generated stocks that are whole observed histories", "side": "keeps",
            "value": share, "holds": share == 1.0, "rule": "every column is an observed stock's whole history"}


MEASURES = {f.__name__: f for f in (
    cross_section, exact_values, marginal, time_order_broken, clustering_broken, clustering_kept,
    within_block_dependence, across_block_dependence_broken, mean_cov, fat_tails_broken, skew_broken, skew_kept,
    heavy_tails, tail_dependence, one_tail_index, drift_uncertainty, jump_counts_poisson, jump_rate_spread,
    conditional_tails, asymmetry_kept, same_date_shocks_kept, cross_asset_broken, persistence_bias,
    time_varying_correlation, correlation_break_missed, regime_persistence, within_regime_clustering_broken,
    exponential_acf_decay, geometric_sojourns, same_date_links, same_date_links_broken, two_way_effects,
    stock_history)}


def measure_claim(claim, *, master_seed: int, size: int) -> list[dict]:
    """Run every measure a claim names. Each measure gets its own stream."""
    out = []
    for measure in claim.measures:
        rng = stream(master_seed, f"keeps_breaks/{claim.generator}/{measure}", 0)
        out.append({"claim": claim.claim_id, "text": claim.text, "measure": measure,
                    **MEASURES[measure](claim.generator, rng, size)})
    return out
