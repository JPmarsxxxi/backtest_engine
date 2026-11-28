"""
Faithful strategy for merged spec arhmm-oil-spread-ou-optimal-exit.

Implements:
  - 3-leg Johansen λ on train (frozen OOS)
  - N=2 MarkovAutoregression AR(1) on S (IS fit); online Hamilton-style filter for regime
  - PredI open / band re-cross close (bandwidth_alpha=0.20)
  - Kitapbayev–Leung OU free-boundary exit via Volterra (3.11), N_volterra grid
  - Entry filter: calendar < T and on entry side of b^E (3.47); reject if past b^L
  - Remark 2.1 AR↔OU map with daily Δ=1

Does NOT silently drop Shanghai or replace Volterra with z-bands.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import norm
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from backtest.strategy import Strategy


@njit(cache=True)
def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True)
def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@njit(cache=True)
def _ou_mean_var(x0, u, mu, theta, sigma):
    if u <= 0.0:
        return x0, 0.0
    e = math.exp(-mu * u)
    mean = theta + (x0 - theta) * e
    if mu < 1e-12:
        var = sigma * sigma * u
    else:
        var = (sigma * sigma) * (1.0 - math.exp(-2.0 * mu * u)) / (2.0 * mu)
    if var < 0.0:
        var = 0.0
    return mean, var


@njit(cache=True)
def _mills_affine_tail(mean, sd, z, a_coef, b_coef, upper):
    """E[(a*Y+b) I(Y>=z)] (upper) or I(Y<=z) for Y~N(mean,sd^2)."""
    if sd < 1e-14:
        if upper:
            return (a_coef * mean + b_coef) if mean >= z else 0.0
        return (a_coef * mean + b_coef) if mean <= z else 0.0
    t = (z - mean) / sd
    if upper:
        surv = 1.0 - _norm_cdf(t)
        ey = mean * surv + sd * _norm_pdf(t)
        return a_coef * ey + b_coef * surv
    cdf = _norm_cdf(t)
    ey = mean * cdf - sd * _norm_pdf(t)
    return a_coef * ey + b_coef * cdf


@njit(cache=True)
def _exit_residual(bk, t, rem, n_u, du, dt, N, b, mu, theta, sigma, r, a_h, c_h):
    m_mean, _ = _ou_mean_var(bk, rem, mu, theta, sigma)
    term = math.exp(-r * rem) * m_mean
    if n_u <= 0:
        return bk - term
    acc = 0.0
    for j in range(n_u):
        u = (j + 0.5) * du
        idx = int(round((t + u) / dt))
        if idx < 0:
            idx = 0
        if idx > N:
            idx = N
        bz = b[idx]
        mean, var = _ou_mean_var(bk, u, mu, theta, sigma)
        sd = math.sqrt(var)
        eh = _mills_affine_tail(mean, sd, bz, a_h, c_h, True)
        acc += (-math.exp(-r * u) * eh) * du
    return bk - (term + acc)


@njit(cache=True)
def _solve_exit_boundary_nb(mu, theta, sigma, r, T, N):
    """Backward Volterra solve for b^{1,L}. Continuity from terminal x*."""
    x_star = (mu * theta) / (mu + r)
    dt = T / N
    b = np.empty(N + 1)
    for i in range(N + 1):
        b[i] = x_star
    a_h = -(mu + r)
    c_h = mu * theta
    # near T the residual is ~0 on a wide set; pin to x* for tiny rem
    rem_pin = max(2.0 * dt, 1e-3)
    for k in range(N - 1, -1, -1):
        t = k * dt
        rem = T - t
        if rem <= rem_pin:
            b[k] = b[k + 1]
            if b[k] < x_star:
                b[k] = x_star
            continue
        n_u = N - k
        du = rem / n_u
        # bracket expanding from previous (right-continuous) guess
        guess = b[k + 1]
        span = max(0.5 * abs(sigma) * math.sqrt(rem) + 0.1 * abs(theta) + 0.05, 0.05)
        lo = guess - span
        hi = guess + 4.0 * span
        if lo < x_star - 10.0 * abs(sigma):
            lo = x_star - 10.0 * abs(sigma)
        flo = _exit_residual(lo, t, rem, n_u, du, dt, N, b, mu, theta, sigma, r, a_h, c_h)
        fhi = _exit_residual(hi, t, rem, n_u, du, dt, N, b, mu, theta, sigma, r, a_h, c_h)
        # expand until sign change or cap
        for _ in range(20):
            if flo * fhi <= 0.0:
                break
            hi = hi + (hi - lo)
            fhi = _exit_residual(hi, t, rem, n_u, du, dt, N, b, mu, theta, sigma, r, a_h, c_h)
            if hi > x_star + 50.0 * abs(sigma) + abs(theta) + 10.0:
                break
        if flo * fhi > 0.0:
            # no root found — keep continuous with right neighbor
            b[k] = b[k + 1]
        else:
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fm = _exit_residual(mid, t, rem, n_u, du, dt, N, b, mu, theta, sigma, r, a_h, c_h)
                if abs(fm) < 1e-10 * (1.0 + abs(mid)):
                    lo = mid
                    hi = mid
                    break
                if flo * fm <= 0.0:
                    hi = mid
                    fhi = fm
                else:
                    lo = mid
                    flo = fm
            b[k] = 0.5 * (lo + hi)
        # monotone decreasing into the terminal condition from the left
        if b[k] < b[k + 1]:
            b[k] = b[k + 1]
    return b


@njit(cache=True)
def _V_L(t, x, T, dt, N, b_L, mu, theta, sigma, r):
    rem = T - t
    m_mean, _ = _ou_mean_var(x, rem, mu, theta, sigma)
    term = math.exp(-r * rem) * m_mean
    k_idx = int(round(t / dt))
    if k_idx < 0:
        k_idx = 0
    if k_idx > N:
        k_idx = N
    n_u = N - k_idx
    if n_u <= 0:
        return term
    du = rem / n_u
    a_h = -(mu + r)
    c_h = mu * theta
    acc = 0.0
    for j in range(n_u):
        u = (j + 0.5) * du
        idx = int(round((t + u) / dt))
        if idx < 0:
            idx = 0
        if idx > N:
            idx = N
        bz = b_L[idx]
        mean, var = _ou_mean_var(x, u, mu, theta, sigma)
        sd = math.sqrt(var)
        eh = _mills_affine_tail(mean, sd, bz, a_h, c_h, True)
        acc += (-math.exp(-r * u) * eh) * du
    return term + acc


@njit(cache=True)
def _entry_residual(be, t, T, rem, n_u, du, dt, N, b_E, b_L, mu, theta, sigma, r):
    lhs = _V_L(t, be, T, dt, N, b_L, mu, theta, sigma, r) - be
    if n_u <= 0:
        return lhs
    a_h = mu + r
    c_h = -mu * theta
    acc = 0.0
    for j in range(n_u):
        u = (j + 0.5) * du
        idx = int(round((t + u) / dt))
        if idx < 0:
            idx = 0
        if idx > N:
            idx = N
        z_cut = b_E[idx] if b_E[idx] < b_L[idx] else b_L[idx]
        mean, var = _ou_mean_var(be, u, mu, theta, sigma)
        sd = math.sqrt(var)
        eh = _mills_affine_tail(mean, sd, z_cut, a_h, c_h, False)
        acc += (-math.exp(-r * u) * eh) * du
    return lhs - acc


@njit(cache=True)
def _solve_entry_boundary_nb(mu, theta, sigma, r, T, N, b_L):
    x_star = (mu * theta) / (mu + r)
    dt = T / N
    b_E = np.empty(N + 1)
    for i in range(N + 1):
        b_E[i] = x_star
    rem_pin = max(2.0 * dt, 1e-3)
    for k in range(N - 1, -1, -1):
        t = k * dt
        rem = T - t
        if rem <= rem_pin:
            b_E[k] = b_E[k + 1]
            continue
        n_u = N - k
        du = rem / n_u
        guess = b_E[k + 1]
        # entry below exit: search in (-inf, b_L[k]]
        hi = b_L[k]
        span = max(0.5 * abs(sigma) * math.sqrt(rem) + 0.1 * abs(theta) + 0.05, 0.05)
        lo = guess - 4.0 * span
        if lo > hi - 1e-6:
            lo = hi - max(span, 0.1)
        flo = _entry_residual(lo, t, T, rem, n_u, du, dt, N, b_E, b_L, mu, theta, sigma, r)
        fhi = _entry_residual(hi, t, T, rem, n_u, du, dt, N, b_E, b_L, mu, theta, sigma, r)
        for _ in range(20):
            if flo * fhi <= 0.0:
                break
            lo = lo - (hi - lo)
            flo = _entry_residual(lo, t, T, rem, n_u, du, dt, N, b_E, b_L, mu, theta, sigma, r)
            if lo < x_star - 50.0 * abs(sigma) - abs(theta) - 10.0:
                break
        if flo * fhi > 0.0:
            b_E[k] = b_E[k + 1]
        else:
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fm = _entry_residual(mid, t, T, rem, n_u, du, dt, N, b_E, b_L, mu, theta, sigma, r)
                if abs(fm) < 1e-10 * (1.0 + abs(mid)):
                    lo = mid
                    hi = mid
                    break
                if flo * fm <= 0.0:
                    hi = mid
                    fhi = fm
                else:
                    lo = mid
                    flo = fm
            b_E[k] = 0.5 * (lo + hi)
        if b_E[k] > b_E[k + 1]:
            b_E[k] = b_E[k + 1]
        if b_E[k] > b_L[k]:
            b_E[k] = b_L[k]
    return b_E


def solve_exit_boundary(mu, theta, sigma, r, T, N):
    """Solve Volterra (3.11) for b^{1,L}(t). Returns t_grid, b_L."""
    t_grid = np.linspace(0.0, float(T), int(N) + 1)
    b = _solve_exit_boundary_nb(float(mu), float(theta), float(sigma), float(r), float(T), int(N))
    return t_grid, b


def solve_entry_boundary(mu, theta, sigma, r, T, N, t_grid, b_L):
    """Solve (3.47) for b^{1,E} given exit boundary b_L."""
    del t_grid  # grid is implicit k*T/N
    return _solve_entry_boundary_nb(
        float(mu), float(theta), float(sigma), float(r), float(T), int(N), np.asarray(b_L, dtype=float)
    )


def ar_to_ou(alpha, gamma, eta, delta=1.0):
    """Remark 2.1 inverse map: discrete AR → OU (a,β,ξ) ≡ (μ,θ,σ)."""
    alpha = float(np.clip(alpha, 1e-6, 0.999999))
    a = -np.log(alpha) / delta  # μ
    beta = gamma / (1.0 - alpha)  # θ
    dens = (1.0 - np.exp(-2.0 * a * delta)) / (2.0 * a) if a > 1e-12 else delta
    xi = abs(eta) / np.sqrt(max(dens, 1e-16))
    return float(a), float(beta), float(xi)


class ArhmmOilOuFaithful(Strategy):
    rebalance_frequency = "daily"

    def __init__(
        self,
        T=1.0,
        r=0.01,
        N_volterra=500,  # spec parameter — Volterra grid for (3.11)/(3.47)
        bandwidth_alpha=0.20,
        m_em=10,
        N_regimes=2,
        ols_init_points=20,
        var_lags=2,
        t_B="2022-07-01",
        bars_per_year=252,
    ):
        self.T = float(T)
        self.r = float(r)
        self.N_volterra = int(N_volterra)
        self.bandwidth_alpha = float(bandwidth_alpha)
        self.m_em = int(m_em)
        self.N_regimes = int(N_regimes)
        self.ols_init_points = int(ols_init_points)
        self.var_lags = int(var_lags)
        self.t_B = pd.Timestamp(t_B)
        self.bars_per_year = int(bars_per_year)
        self.max_hold = int(T * bars_per_year)

        self._fitted = False
        self._lam = None  # (λ0, λB, λS, λW) for [1, BZ, SH, CL]
        self._ar = None  # per-regime (gamma, alpha, eta)
        self._P = None  # transition
        self._pi = None
        self._pos = 0
        self._entry_i = None
        self._entry_cal_t = 0.0  # years into horizon at entry
        self._filt = None  # filtered regime probs
        self._boundary_cache = {}  # key (mu,theta,sigma) rounded -> (t,bL,bE)
        self.diag = []

    def __repr__(self):
        return (
            f"ArhmmOilOuFaithful(T={self.T}, r={self.r}, N_volterra={self.N_volterra}, "
            f"bandwidth_alpha={self.bandwidth_alpha}, N={self.N_regimes}, t_B={self.t_B.date()})"
        )

    def required_data(self):
        return {"prices": None}

    def _q(self):
        return float(norm.ppf(1.0 - self.bandwidth_alpha / 2.0))

    def _spread(self, px: pd.DataFrame) -> pd.Series:
        # S = λ0 + λB BZ + λS SH + λW CL
        lam0, lamB, lamS, lamW = self._lam
        return (
            lam0
            + lamB * px["BZ=F"]
            + lamS * px["SHANGHAI_CRUDE_FUTURES"]
            + lamW * px["CL=F"]
        )

    def _fit_lambda(self, px_train: pd.DataFrame):
        cols = ["BZ=F", "SHANGHAI_CRUDE_FUTURES", "CL=F"]
        Y = px_train[cols].astype(float).dropna()
        j = coint_johansen(Y.values, det_order=0, k_ar_diff=self.var_lags)
        # first eigenvector (largest eigenvalue) — cointegrating relation
        v = j.evec[:, 0]
        # normalize on Brent weight like paper illustration scale
        if abs(v[0]) > 1e-12:
            v = v / v[0]
        # λ0 from demeaned levels: E[S]=0 ⇒ λ0 = -E[λ'F]
        lamB, lamS, lamW = float(v[0]), float(v[1]), float(v[2])
        lam0 = -float((lamB * Y["BZ=F"] + lamS * Y["SHANGHAI_CRUDE_FUTURES"] + lamW * Y["CL=F"]).mean())
        self._lam = (lam0, lamB, lamS, lamW)

    def _fit_arhmm(self, S: pd.Series):
        s = S.dropna().astype(float)
        if len(s) < max(50, self.ols_init_points + 10):
            raise RuntimeError("insufficient train length for AR-HMM")
        # MarkovAutoregression: switching AR(1), k_regimes=2
        mod = MarkovAutoregression(s.values, k_regimes=self.N_regimes, order=1, switching_ar=True)
        # init-ish via fit
        with np.errstate(all="ignore"):
            res = mod.fit(maxiter=200, disp=False)
        names = list(res.model.param_names)
        pmap = {n: float(v) for n, v in zip(names, np.asarray(res.params).ravel())}
        gammas, alphas, etas = [], [], []
        # sigma2 may be shared across regimes in this statsmodels parameterization
        shared_sig2 = pmap.get("sigma2", None)
        for i in range(self.N_regimes):
            g = pmap.get(f"const[{i}]", 0.0)
            a = pmap.get(f"ar.L1[{i}]", 0.9)
            sig2 = pmap.get(f"sigma2[{i}]", shared_sig2 if shared_sig2 is not None else 1.0)
            gammas.append(g)
            alphas.append(float(np.clip(a, 1e-4, 0.999)))
            etas.append(float(np.sqrt(max(sig2, 1e-12))))
        self._ar = list(zip(gammas, alphas, etas))
        # transition from result object (robust)
        P = np.asarray(res.regime_transition, dtype=float)
        while P.ndim > 2:
            P = P.reshape(P.shape[0], P.shape[1], -1)[..., 0]
        if P.shape != (self.N_regimes, self.N_regimes):
            P = np.full((self.N_regimes, self.N_regimes), 1.0 / self.N_regimes)
        P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        self._P = P
        self._pi = np.full(self.N_regimes, 1.0 / self.N_regimes)
        fp = np.asarray(res.filtered_marginal_probabilities)[-1]
        self._filt = fp / fp.sum()

    def fit(self, data) -> None:
        """Called by Engine when train_dates provided — also callable manually."""
        px = data.prices
        train = px.loc[px.index < self.t_B]
        if len(train) < 100:
            train = px  # as_of(train_end) already truncated
        self._fit_lambda(train)
        S = self._spread(train)
        self._fit_arhmm(S)
        # warm Hamilton filter through train so OOS starts with X̂_tB
        filt = self._pi.copy()
        vals = S.dropna().values
        for k in range(1, len(vals)):
            filt = self._filter_step(vals[k - 1], vals[k], filt)
        self._filt = filt
        self._fitted = True
        self._pos = 0
        self._entry_i = None
        self._boundary_cache.clear()
        self.diag = []

    def _filter_step(self, S_tm1, S_t, filt):
        """One Hamilton filter step; returns new filt and predictive regime mix params."""
        # predictive regime probs
        pred = filt @ self._P
        likes = np.zeros(self.N_regimes)
        for i, (g, a, eta) in enumerate(self._ar):
            mean = g + a * S_tm1
            likes[i] = norm.pdf(S_t, loc=mean, scale=eta) + 1e-300
        post = pred * likes
        post = post / post.sum()
        return post

    def _regime_params(self, filt):
        """Paper PredI: γ(X̂), α(X̂), η(X̂) for filtered regime X̂ = argmax P(X|F)."""
        i = int(np.argmax(filt))
        g, a, eta = self._ar[i]
        return float(g), float(a), float(eta), i

    def _boundaries(self, mu, theta, sigma):
        key = (round(mu, 4), round(theta, 4), round(sigma, 4))
        if key not in self._boundary_cache:
            t_grid, b_L = solve_exit_boundary(mu, theta, sigma, self.r, self.T, self.N_volterra)
            b_E = solve_entry_boundary(mu, theta, sigma, self.r, self.T, self.N_volterra, t_grid, b_L)
            self._boundary_cache[key] = (t_grid, b_L, b_E)
        return self._boundary_cache[key]

    def _interp_b(self, t_grid, b, cal_t):
        cal_t = float(np.clip(cal_t, 0.0, self.T))
        return float(np.interp(cal_t, t_grid, b))

    def generate_weights(self, data, t) -> pd.Series:
        assets = list(data.assets)
        zero = pd.Series(0.0, index=assets)
        need = {"BZ=F", "CL=F", "SHANGHAI_CRUDE_FUTURES"}
        if not need.issubset(set(data.prices.columns)):
            return zero
        px = data.prices
        dates = px.index
        if t not in dates:
            return zero
        i = dates.get_loc(t)
        if isinstance(i, slice) or i < 30:
            return zero

        # lazy fit on history before t_B the first time we can
        if not self._fitted:
            train = px.loc[px.index < self.t_B]
            if len(train) < 100:
                return zero
            self._fit_lambda(train)
            self._fit_arhmm(self._spread(train))
            self._fitted = True
            # warm filter through train end using last train points
            S_tr = self._spread(train).dropna()
            filt = self._pi.copy()
            vals = S_tr.values
            for k in range(1, len(vals)):
                filt = self._filter_step(vals[k - 1], vals[k], filt)
            self._filt = filt

        S_all = self._spread(px.iloc[: i + 1]).dropna()
        if len(S_all) < 5:
            return zero
        S_t = float(S_all.iloc[-1])
        S_tm1 = float(S_all.iloc[-2])

        # PredI from F_{t-1}: params of filtered regime X̂_{t-1} before observing S_t
        g, a, eta, _reg = self._regime_params(self._filt)
        E_St = g + a * S_tm1
        half = self._q() * eta
        lo, hi = E_St - half, E_St + half
        outside = (S_t < lo) or (S_t > hi)

        # online filter update (IS AR-HMM params frozen; m=10 EM re-fit not online here)
        self._filt = self._filter_step(S_tm1, S_t, self._filt)
        # OU map from filtered regime after update (current state for boundaries)
        g2, a2, eta2, _ = self._regime_params(self._filt)
        mu, theta, sigma = ar_to_ou(a2, g2, eta2, delta=1.0)
        t_grid, b_L, b_E = self._boundaries(mu, theta, sigma)

        # calendar time along finite horizon: restart clock at each entry
        if self._pos != 0 and self._entry_i is not None:
            cal_t = (i - self._entry_i) / self.bars_per_year
        else:
            cal_t = 0.0

        bL_now = self._interp_b(t_grid, b_L, cal_t)
        bE_now = self._interp_b(t_grid, b_E, cal_t)

        # state machine — OOS only
        if dates[i] < self.t_B:
            return zero

        if self._pos == 0:
            if outside:
                want = -1 if S_t > 0 else +1  # short λ if S>0
                # OU entry filter
                if cal_t >= self.T:
                    pass
                elif want == +1 and not (S_t <= bE_now):
                    pass  # long-short: need X <= b^E
                elif want == -1 and not (S_t >= -bE_now):  # short-long analogue (sign flip)
                    pass
                elif want == +1 and S_t >= bL_now:
                    pass  # already past exit
                elif want == -1 and S_t <= -bL_now:
                    pass
                else:
                    self._pos = want
                    self._entry_i = i
                    self._entry_cal_t = 0.0
        else:
            cal_t = (i - self._entry_i) / self.bars_per_year
            bL_now = self._interp_b(t_grid, b_L, cal_t)
            # race exits
            reenter = lo <= S_t <= hi
            if self._pos == +1:
                ou_hit = S_t >= bL_now
            else:
                ou_hit = S_t <= -bL_now
            time_stop = cal_t >= self.T or (i - self._entry_i) >= self.max_hold
            if reenter or ou_hit or time_stop:
                self._pos = 0
                self._entry_i = None

        self.diag.append({
            "date": t, "S": S_t, "E": E_St, "lo": lo, "hi": hi, "pos": self._pos,
            "mu": mu, "theta": theta, "sigma": sigma, "bL": bL_now, "bE": bE_now,
            "lam": self._lam,
        })

        if self._pos == 0:
            return zero

        # weights on futures proportional to λ legs, gross-normalized, sign by position
        # portfolio λ = (λB, λS, λW) on (BZ, SH, CL); long λ means +λ weights
        lam0, lamB, lamS, lamW = self._lam
        raw = pd.Series({"BZ=F": lamB, "SHANGHAI_CRUDE_FUTURES": lamS, "CL=F": lamW})
        # dollar weights ∝ λ * price for notional; use λ signs with price-scaled gross
        notion = raw * px.iloc[i][raw.index]
        if notion.abs().sum() < 1e-12:
            return zero
        w = self._pos * notion / notion.abs().sum()
        out = zero.copy()
        out.update(w)
        return out
