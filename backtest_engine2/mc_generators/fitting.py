"""Shared fitting: covariance routes, likelihoods, robust errors, constraint checks.

Nothing here clamps, jitters or retries. A fit that cannot be honoured raises `FitRefused`.
Sources: covariance routes P3, P6 (Glasserman 2.3.3); robust errors V9 (Bollerslev-Wooldridge
1992); the t law M4 (Lange, Little and Taylor 1989, App. A.1-A.3); GARCH V1, V8 (Bollerslev 1986);
DCC M1 (Engle 2002, eqs. 23, 29, 33); jump cumulants P12 (Press 1967, eqs. II.6, II.9-II.13).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import optimize, special, stats

from .base import FitRefused

LOG2PI = math.log(2 * math.pi)


# ------------------------------------------------------------------------------------------ covariance routes
@dataclass(frozen=True)
class Factor:
    matrix: np.ndarray   # A with A A' = covariance (n x rank)
    rank: int
    method: str          # "cholesky" or "eigen (positive part)"

    def to_dict(self) -> dict:
        return {"rank": self.rank, "method": self.method, "size": int(self.matrix.shape[0])}


SINGULAR_ROUTES = ("refuse", "eigen")


def numerical_rank(cov: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Rank with numpy's matrix_rank tolerance (largest eigenvalue x n x machine epsilon)."""
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)
    tol = max(values.max(), 0.0) * cov.shape[0] * np.finfo(float).eps
    return int(np.sum(values > tol)), values, vectors


def factor_covariance(cov: np.ndarray, *, singular_route: str, what: str) -> Factor:
    """Cholesky when positive definite; the stated eigen route when singular; refuse when indefinite (P6)."""
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-14 * max(1.0, float(np.abs(cov).max()))):
        raise FitRefused("not_positive_definite", f"The {what} is not symmetric.", "asymmetric", "symmetric")
    rank, values, vectors = numerical_rank(cov)
    n = cov.shape[0]
    tol = max(values.max(), 0.0) * n * np.finfo(float).eps
    negative = values < -tol
    if np.any(negative):
        raise FitRefused("not_positive_definite", f"The {what} has negative eigenvalues, so it is not a covariance.",
                         {"most_negative": float(values.min()), "count": int(negative.sum())},
                         "eigenvalues >= 0")
    if rank == n:
        try:
            return Factor(np.linalg.cholesky(cov), n, "cholesky")
        except np.linalg.LinAlgError:
            pass  # Numerically full rank but Cholesky still fails: treat as singular, per the stated route.
    if singular_route == "refuse":
        raise FitRefused("not_positive_definite", f"The {what} is singular (rank {rank} of {n}).",
                         {"rank": rank, "size": n}, "positive definite, or singular_covariance='eigen'")
    if singular_route != "eigen":
        raise FitRefused("bad_setting", "singular_covariance must be 'refuse' or 'eigen'.", singular_route,
                         list(SINGULAR_ROUTES))
    keep = values > tol
    return Factor(vectors[:, keep] * np.sqrt(values[keep]), int(keep.sum()), "eigen (positive part)")


# ------------------------------------------------------------------------------------------ derivatives and errors
def _steps(x: np.ndarray, relative: float) -> np.ndarray:
    return relative * np.maximum(np.abs(x), 1e-3)


def numeric_jacobian(fun, x: np.ndarray, *, relative: float = 1e-5) -> np.ndarray:
    """Central differences of a vector function: J[i, j] = d fun_i / d x_j."""
    x = np.asarray(x, dtype=float)
    h = _steps(x, relative)
    columns = []
    for j in range(x.size):
        up, down = x.copy(), x.copy()
        up[j] += h[j]
        down[j] -= h[j]
        columns.append((np.asarray(fun(up), dtype=float) - np.asarray(fun(down), dtype=float)) / (2 * h[j]))
    return np.stack(columns, axis=-1)


def sandwich(hessian: np.ndarray, scores: np.ndarray) -> dict:
    """Robust covariance A^-1 B A^-1, with A = -Hessian of the total log-likelihood and B = sum of score
    outer products (V9; Bollerslev-Wooldridge 1992). Reported as unavailable when A is singular."""
    a = -np.asarray(hessian, dtype=float)
    a = (a + a.T) / 2
    b = scores.T @ scores
    try:
        inverse = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return {"covariance": None, "se": None, "note": "information matrix singular; no standard errors"}
    if not np.all(np.isfinite(inverse)) or np.linalg.cond(a) > 1e14:
        return {"covariance": None, "se": None, "note": "information matrix near singular; no standard errors"}
    cov = inverse @ b @ inverse
    diag = np.diag(cov)
    se = np.where(diag >= 0, np.sqrt(np.maximum(diag, 0.0)), np.nan)
    return {"covariance": cov, "se": se, "note": "robust (sandwich) form"}


def two_step_covariance(s1: np.ndarray, a11: np.ndarray, s2: np.ndarray, a21: np.ndarray, a22: np.ndarray) -> dict:
    """Covariance of a second-step estimate that takes a first-step estimate as given: Engle (2002) eq. 33,
    from Newey-McFadden Theorem 6.1 ("the product of two inverted Hessians around an outer product of
    scores"). psi_t = s2_t - A21 A11^-1 s1_t, V = A22^-1 (sum psi psi') A22^-1'. s1 (n, p1) and s2 (n, p2)
    are per-row scores (first-step moments may be stacked from several steps, so A11 need not be symmetric);
    A11 = d sum s1 / d theta1, A21 = d sum s2 / d theta1, A22 = d sum s2 / d theta2."""
    pieces = [s1, a11, s2, a21, a22]
    if not all(np.all(np.isfinite(p)) for p in pieces):
        return {"covariance": None, "se": None, "note": "a score or derivative is not finite; no two-step errors"}
    try:
        psi = s2 - s1 @ np.linalg.solve(a11.T, a21.T)
        inv22 = np.linalg.inv(a22)
    except np.linalg.LinAlgError:
        return {"covariance": None, "se": None, "note": "a Hessian is singular; no two-step errors"}
    cov = inv22 @ (psi.T @ psi) @ inv22.T
    diag = np.diag(cov)
    return {"covariance": cov, "se": np.where(diag >= 0, np.sqrt(np.maximum(diag, 0.0)), np.nan),
            "note": "two-step corrected (Engle 2002 eq. 33; Newey-McFadden Theorem 6.1)"}


def checked_minimize(fun, x0, *, jac, bounds, what: str, max_iter: int = 2000) -> optimize.OptimizeResult:
    """L-BFGS-B. A failure to converge refuses with the optimizer's message (SPEC section 6)."""
    result = optimize.minimize(fun, x0, jac=jac, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50})
    if not result.success or not np.all(np.isfinite(result.x)):
        raise FitRefused("no_convergence", f"The {what} fit did not converge.",
                         {"message": str(result.message), "iterations": int(result.nit),
                          "evaluations": int(result.nfev)}, "a converged optimum")
    return result


def at_bounds(x: np.ndarray, bounds, names: list[str], *, tol: float = 1e-7) -> list[str]:
    """Parameters sitting on a bound. A maximum on a constraint's edge is refused, never returned."""
    hit = []
    for value, (low, high), name in zip(x, bounds, names):
        if low is not None and value - low <= tol * max(1.0, abs(low)):
            hit.append(f"{name} at its lower limit {low:g}")
        if high is not None and high - value <= tol * max(1.0, abs(high)):
            hit.append(f"{name} at its upper limit {high:g}")
    return hit


# ------------------------------------------------------------------------------------------ the t law (M4)
NU_GRID = np.geomspace(2.02, 400.0, 80)  # A search grid, not a default: nu is fitted or stated (SPEC 4).


def std_t_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Student t scaled to variance 1 (requires nu > 2): cov = nu/(nu-2) Psi (Lange Property 2)."""
    scale2 = nu - 2.0
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(math.pi * scale2)
            - (nu + 1) / 2 * np.log1p(z**2 / scale2))


def _local_maxima(values: np.ndarray) -> int:
    inner = (values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])
    return int(inner.sum() + (values[0] > values[1]) + (values[-1] > values[-2]))


def fit_nu_profile(loglik_at, *, what: str) -> dict:
    """Maximise a profile log-likelihood over nu > 2: grid, then a bounded search between neighbours.

    The whole grid profile is returned (Lange recommends profile intervals in small samples). A maximum
    at the grid's top means no heavier tail than the normal can be told apart, so nu is refused there.
    """
    values = np.array([loglik_at(nu) for nu in NU_GRID])
    if not np.all(np.isfinite(values)):
        raise FitRefused("no_convergence", f"The {what} profile likelihood is not finite.", "non-finite", "finite")
    best = int(np.argmax(values))
    profile = {"nu": NU_GRID.tolist(), "loglik": values.tolist(), "local_maxima_on_grid": _local_maxima(values)}
    if best == NU_GRID.size - 1:
        raise FitRefused("not_identified", f"The {what} likelihood still rises at nu = {NU_GRID[-1]:g}: the data "
                         "show no tails heavier than the normal.", {"best_grid_nu": float(NU_GRID[-1])},
                         "an interior maximum in nu")
    if best == 0:
        raise FitRefused("constraint", f"The {what} likelihood is largest at nu = {NU_GRID[0]:g}, at the nu > 2 "
                         "limit, so no finite covariance can be matched.", {"best_grid_nu": float(NU_GRID[0])},
                         "nu > 2 with an interior maximum")
    result = optimize.minimize_scalar(lambda nu: -loglik_at(nu), bounds=(NU_GRID[best - 1], NU_GRID[best + 1]),
                                      method="bounded", options={"xatol": 1e-6})
    nu = float(result.x)
    peak = -float(result.fun)
    cut = peak - stats.chi2.ppf(0.95, 1) / 2
    inside = np.array(NU_GRID)[values >= cut]
    profile.update({"nu_hat": nu, "loglik_max": peak,
                    "profile_interval_95": [float(inside.min()), float(inside.max())],
                    "interval_note": "grid points within the chi-square(1) 95% cut of the profile"})
    if nu <= 2:
        raise FitRefused("constraint", "Fitted nu <= 2, so the covariance does not exist.", nu, "nu > 2")
    return profile


def t_em(y: np.ndarray, nu: float, *, tol: float = 1e-10, max_iter: int = 5000,
         start: tuple[np.ndarray, np.ndarray] | None = None,
         row_weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float, int]:
    """EM for the multivariate t with nu known (Lange et al. A.2-A.3): weights (nu+k)/(nu+delta).

    With row weights omega (S10) the EM maximises sum omega_n l_n: the E-step is unchanged and the M-step
    becomes mu = sum omega u y / sum omega u, Psi = sum omega u r r' / sum omega. omega = 1 is Lange's EM."""
    n, k = y.shape
    omega = np.ones(n) if row_weights is None else row_weights
    if start is not None:
        mu, psi = start
    elif row_weights is None:
        mu, psi = y.mean(axis=0), np.cov(y, rowvar=False, bias=True).reshape(k, k)
    else:
        mu = omega @ y / omega.sum()
        psi = ((y - mu) * omega[:, None]).T @ (y - mu) / omega.sum()
    previous = -np.inf
    for iteration in range(1, max_iter + 1):
        try:
            chol = np.linalg.cholesky(psi)
        except np.linalg.LinAlgError:
            raise FitRefused("not_positive_definite", "The t scale matrix lost positive definiteness during EM.",
                             {"iteration": iteration}, "positive definite") from None
        centred = y - mu
        solved = np.linalg.solve(chol, centred.T)
        delta = np.sum(solved**2, axis=0)
        loglik = float(np.sum(omega * (special.gammaln((nu + k) / 2) - special.gammaln(nu / 2)
                                       - k / 2 * np.log(math.pi * nu) - np.sum(np.log(np.diag(chol)))
                                       - (nu + k) / 2 * np.log1p(delta / nu))))
        weights = omega * (nu + k) / (nu + delta)
        mu = weights @ y / weights.sum()
        centred = y - mu
        psi = (centred * weights[:, None]).T @ centred / (n if row_weights is None else omega.sum())
        if abs(loglik - previous) <= tol * max(1.0, abs(loglik)):
            return mu, psi, loglik, iteration
        previous = loglik
    raise FitRefused("no_convergence", "EM for the t law did not converge.", {"iterations": max_iter, "nu": nu},
                     "a converged EM")


# ------------------------------------------------------------------------------------------ GARCH (V1, V4, V8, V9)
@njit(cache=True)
def garch_loglik(r, theta, ar1, asym, sign):
    """Per-observation Gaussian log-likelihood and analytic scores of AR(1)-or-constant mean, GARCH(1,1),
    optional GJR term. theta = [c, (phi), omega, a_free, (a_ind), beta]; a_ind is the coefficient on shocks
    whose indicator is 1 (sign +1: positive shocks, GJR eq. 9; sign -1: negative shocks). The variance
    recursion starts at the sample mean of squared residuals (Bollerslev 1986, sec. 5, fn. 4-5)."""
    n_mean = 2 if ar1 else 1
    p = theta.size
    c = theta[0]
    phi = theta[1] if ar1 else 0.0
    k = n_mean
    omega = theta[k]
    a_free = theta[k + 1]
    a_ind = theta[k + 2] if asym else a_free
    beta = theta[k + 3] if asym else theta[k + 2]
    beta_index = k + 3 if asym else k + 2
    start = 1 if ar1 else 0
    n = r.size - start
    e = np.empty(n)
    de = np.zeros((n, p))
    for t in range(n):
        tt = t + start
        if ar1:
            e[t] = r[tt] - c - phi * r[tt - 1]
            de[t, 0] = -1.0
            de[t, 1] = -r[tt - 1]
        else:
            e[t] = r[tt] - c
            de[t, 0] = -1.0
    s2 = 0.0
    ds2 = np.zeros(p)
    for t in range(n):
        s2 += e[t] * e[t]
        for j in range(n_mean):
            ds2[j] += 2.0 * e[t] * de[t, j]
    s2 /= n
    ds2 /= n
    h = np.empty(n)
    dh = np.zeros((n, p))
    h[0] = s2
    for j in range(p):
        dh[0, j] = ds2[j]
    ok = s2 > 0
    for t in range(1, n):
        prev = e[t - 1]
        ind = prev > 0 if sign > 0 else prev < 0
        a = a_ind if ind else a_free
        e2 = prev * prev
        h[t] = omega + a * e2 + beta * h[t - 1]
        for j in range(p):
            dh[t, j] = beta * dh[t - 1, j]
        dh[t, k] += 1.0
        if asym:
            if ind:
                dh[t, k + 2] += e2
            else:
                dh[t, k + 1] += e2
        else:
            dh[t, k + 1] += e2
        dh[t, beta_index] += h[t - 1]
        for j in range(n_mean):
            dh[t, j] += 2.0 * a * prev * de[t - 1, j]
        if not h[t] > 0:
            ok = False
            break
    ll = np.full(n, -1e10)
    scores = np.zeros((n, p))
    if not ok:
        return ll, scores, e, h, False
    for t in range(n):
        ll[t] = -0.5 * (1.8378770664093453 + math.log(h[t]) + e[t] * e[t] / h[t])
        u = -0.5 * (1.0 / h[t] - e[t] * e[t] / (h[t] * h[t]))
        v = e[t] / h[t]
        for j in range(p):
            scores[t, j] = u * dh[t, j] - v * de[t, j]
    return ll, scores, e, h, True


@njit(cache=True)
def garch_simulate(z, c, phi, omega, a_free, a_ind, beta, sign, h_start, r_prev):
    """Exact recursion on the grid. z: (steps, assets) standardized shocks; per-asset parameter vectors."""
    steps, n_assets = z.shape
    out = np.empty((steps, n_assets))
    for i in range(n_assets):
        h = h_start[i]
        last = r_prev[i]
        for t in range(steps):
            e = math.sqrt(h) * z[t, i]
            r = c[i] + phi[i] * last + e
            out[t, i] = r
            ind = e > 0 if sign > 0 else e < 0
            a = a_ind[i] if ind else a_free[i]
            h = omega[i] + a * e * e + beta[i] * h
            last = r
    return out


# ------------------------------------------------------------------------------------------ DCC (M1)
@njit(cache=True)
def dcc_loglik(eps, s, a, b):
    """Per-observation correlation log-likelihood, Engle (2002) eq. 29, with Q_t from eq. 23 started at S.
    Returns (l_t, ok). l_t = -0.5 (log|R_t| + e'R^-1 e - e'e)."""
    n, k = eps.shape
    q = s.copy()
    ll = np.empty(n)
    for t in range(n):
        if t > 0:
            for i in range(k):
                for j in range(k):
                    q[i, j] = (1 - a - b) * s[i, j] + a * eps[t - 1, i] * eps[t - 1, j] + b * q[i, j]
        d = np.empty(k)
        for i in range(k):
            if not q[i, i] > 0:
                return ll, False
            d[i] = 1.0 / math.sqrt(q[i, i])
        r = np.empty((k, k))
        for i in range(k):
            for j in range(k):
                r[i, j] = q[i, j] * d[i] * d[j]
        lower = np.zeros((k, k))
        for i in range(k):  # Cholesky by hand so a non-PD R returns a flag instead of raising.
            for j in range(i + 1):
                total = r[i, j]
                for m in range(j):
                    total -= lower[i, m] * lower[j, m]
                if i == j:
                    if not total > 0:
                        return ll, False
                    lower[i, i] = math.sqrt(total)
                else:
                    lower[i, j] = total / lower[j, j]
        logdet = 0.0
        for i in range(k):
            logdet += 2.0 * math.log(lower[i, i])
        y = np.empty(k)
        quad = 0.0
        plain = 0.0
        for i in range(k):
            total = eps[t, i]
            for m in range(i):
                total -= lower[i, m] * y[m]
            y[i] = total / lower[i, i]
            quad += y[i] * y[i]
            plain += eps[t, i] * eps[t, i]
        ll[t] = -0.5 * (logdet + quad - plain)
    return ll, True


@njit(cache=True)
def dcc_simulate(u, s, a, b, q_start):
    """Correlated standardized shocks from Q_t (eq. 23): eps_t = chol(R_t) u_t, with Q for the first step
    equal to q_start and Q_{t+1} = (1-a-b) S + a eps_t eps_t' + b Q_t. u: (steps, k) unit-variance,
    uncorrelated draws. Returns (eps, the (0,1) correlation path for checks)."""
    steps, k = u.shape
    q = q_start.copy()
    out = np.empty((steps, k))
    rho01 = np.empty(steps)
    last = np.zeros(k)
    for t in range(steps):
        if t > 0:
            for i in range(k):
                for j in range(k):
                    q[i, j] = (1 - a - b) * s[i, j] + a * last[i] * last[j] + b * q[i, j]
        r = np.empty((k, k))
        for i in range(k):
            for j in range(k):
                r[i, j] = q[i, j] / math.sqrt(q[i, i] * q[j, j])
        lower = np.linalg.cholesky(r)
        for i in range(k):
            total = 0.0
            for m in range(i + 1):
                total += lower[i, m] * u[t, m]
            out[t, i] = total
            last[i] = total
        rho01[t] = r[0, 1] if k > 1 else 1.0
    return out, rho01


# ------------------------------------------------------------------------------------------ regimes (S10)
@njit(cache=True)
def regime_step_loglik(x, mu, var, g, delta):
    """Per-step log predictive density of a normal-state hidden Markov model, the same scaled forward filter
    as regime._per_step_loglik (repo hmm._logdens and hmm._dens, then the forward recursion), compiled so
    the weighted fit can evaluate it many times. Returns (per-step log density, filtered probabilities)."""
    n = x.size
    k = mu.size
    p = np.empty((n, k))
    m = np.empty(n)
    for t in range(n):
        for j in range(k):
            p[t, j] = -0.5 * ((x[t] - mu[j]) ** 2 / var[j] + math.log(var[j]) + LOG2PI)
        m[t] = p[t].max()
        for j in range(k):
            p[t, j] = math.exp(p[t, j] - m[t])
    a = np.empty((n, k))
    out = np.empty(n)
    u = delta * p[0]
    for t in range(n):
        if t > 0:
            u = (a[t - 1] @ g) * p[t]
        c = u.sum()
        a[t] = u / c
        out[t] = math.log(c) + m[t]
    return out, a



# ------------------------------------------------------------------------------------------ jumps (P12)
def sample_cumulants(x: np.ndarray, row_weights: np.ndarray | None = None) -> np.ndarray:
    """First four sample cumulants from raw sample moments (Press eq. II.9; columns are assets). With row
    weights (S10) the raw moments are weighted means sum w x^r / sum w; equal weights give Press's."""
    if row_weights is None:
        m1, m2, m3, m4 = (np.mean(x**r, axis=0) for r in (1, 2, 3, 4))
    else:
        w = row_weights.reshape(-1, *([1] * (np.ndim(x) - 1)))
        m1, m2, m3, m4 = (np.sum(w * x**r, axis=0) / row_weights.sum() for r in (1, 2, 3, 4))
    return np.array([m1, m2 - m1**2, m3 - 3 * m1 * m2 + 2 * m1**3,
                     m4 - 4 * m1 * m3 - 3 * m2**2 + 12 * m1**2 * m2 - 6 * m1**4])


def press_solve(k1: float, k2: float, k3: float, k4: float) -> dict:
    """Solve Press's four cumulant equations (II.6) for (lambda, theta, sigma1^2, sigma2^2).

    With c = K3/K1, substitution gives 2 theta^4 - 4 c theta^2 + 3 (K4/K1) theta - c^2 = 0 (Press II.10,
    derived here from II.6). Press: of its real roots, take the one with lambda = K1/theta > 0. Negative
    variances are refused (Press zeroed them, fn. 5)."""
    if not all(math.isfinite(v) for v in (k1, k2, k3, k4)) or k1 == 0:
        raise FitRefused("no_valid_root", "The first cumulant is zero, so lambda = K1/theta has no solution.",
                         {"K1": k1}, "K1 != 0")
    c = k3 / k1
    roots = np.roots([2.0, 0.0, -4.0 * c, 3.0 * k4 / k1, -c * c])
    real = [float(r.real) for r in roots if abs(r.imag) <= 1e-9 * max(1.0, abs(r))]
    admissible = [r for r in real if r != 0 and k1 / r > 0]
    if not admissible:
        raise FitRefused("no_valid_root", "No real root of Press's equation gives a positive jump rate.",
                         {"roots": [complex(r) for r in roots], "K1": k1}, "a real root with K1/theta > 0")
    if len(admissible) > 1:
        raise FitRefused("no_valid_root", "More than one root gives a positive jump rate; Press's rule picks "
                         "one only when the two real roots have opposite signs.", {"admissible": admissible},
                         "exactly one admissible root")
    theta = admissible[0]
    lam = k1 / theta
    sigma2_sq = (c - theta**2) / 3.0
    sigma1_sq = k2 - lam * (theta**2 + sigma2_sq)
    values = {"lambda": lam, "theta": theta, "sigma1_sq": sigma1_sq, "sigma2_sq": sigma2_sq}
    negative = {name: v for name, v in (("sigma1_sq", sigma1_sq), ("sigma2_sq", sigma2_sq)) if not v > 0}
    if negative:
        raise FitRefused("negative_variance", "A cumulant-matched variance is not positive.",
                         {"values": values, "not_positive": negative}, "both variances > 0")
    return values


def jump_cumulants(lam: float, theta: float, sigma1_sq: float, sigma2_sq: float) -> np.ndarray:
    """Population cumulants of Press's one-step change (eq. II.6)."""
    return np.array([lam * theta, sigma1_sq + lam * (theta**2 + sigma2_sq),
                     lam * theta * (theta**2 + 3 * sigma2_sq),
                     lam * (theta**4 + 6 * theta**2 * sigma2_sq + 3 * sigma2_sq**2)])
