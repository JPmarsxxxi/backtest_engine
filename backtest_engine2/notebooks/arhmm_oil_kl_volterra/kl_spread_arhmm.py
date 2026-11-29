"""Stage-2 econometrics for spec `arhmm-oil-spread-ou-optimal-exit`.

Pure estimation, no engine dependency. Two objects:

  JohansenSpread   3-leg cointegration spread S_t = l0 + sum_i l_i F^i_t, estimated on WEEKLY
                   prices (spec.filters[0]), applied to DAILY prices.
  ARHMM            N=2 regime-switching AR(1) on S with filter-based EM (Hamilton filter +
                   Baum-Welch smoother), OLS init from the first `ols_init_points` daily points,
                   plus the Remark 2.1 discrete->continuous OU map.

Notation is paper-native throughout:
  a-2309-00875:  S_t, gamma(X), alpha(X), eta(X), X (Markov state), Pi (transition)
  a-1701-00875:  mu, theta, sigma   (recovered from gamma/alpha/eta via Remark 2.1)

Written blind to notebooks/arhmm_oil_faithful/faithful_strategy.py (independent cross-check).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# statsmodels coint_johansen critical-value columns: 90%, 95%, 99%
_CV_COL = {0.10: 0, 0.05: 1, 0.01: 2}


# --------------------------------------------------------------------------- spread
@dataclass
class JohansenSpread:
    """S_t = l0 + sum_i l_i F^i_t, with l normalised so the first asset's loading is 1.

    `numeraire` is the leg whose coefficient is pinned to 1 (Brent, per the spec's
    illustration S_t = F^B - 0.6982 F^S - 0.3402 F^W + 0.4322).
    """
    numeraire: str
    var_lags: int = 2
    det_order: int = 0
    alpha_level: float = 0.05

    lam: pd.Series | None = None          # l_i, indexed by asset (numeraire == 1.0)
    l0: float = np.nan                    # l0, the constant
    assets: list[str] = field(default_factory=list)
    trace_stat: np.ndarray | None = None
    trace_cv: np.ndarray | None = None
    rank: int = -1

    # k_ar_diff is the number of lagged DIFFERENCES; a VAR(p) in levels -> p-1 of them.
    @property
    def k_ar_diff(self) -> int:
        return max(self.var_lags - 1, 1)

    def fit(self, prices_daily: pd.DataFrame, weekly_rule: str = "W-FRI") -> "JohansenSpread":
        px_w = prices_daily.resample(weekly_rule).last().dropna(how="any")
        self.assets = list(prices_daily.columns)
        res = coint_johansen(px_w[self.assets].to_numpy(), self.det_order, self.k_ar_diff)

        self.trace_stat = np.asarray(res.lr1, float)
        self.trace_cv = np.asarray(res.cvt, float)[:, _CV_COL[self.alpha_level]]
        # trace test: sequentially test H0: rank <= r. rank = first r not rejected.
        rank = 0
        for r in range(len(self.trace_stat)):
            if self.trace_stat[r] > self.trace_cv[r]:
                rank = r + 1
            else:
                break
        self.rank = rank

        vec = np.asarray(res.evec, float)[:, 0]          # first cointegrating vector
        i0 = self.assets.index(self.numeraire)
        if abs(vec[i0]) < 1e-12:
            raise ValueError(f"numeraire {self.numeraire} has ~zero loading in the coint vector")
        vec = vec / vec[i0]                               # pin numeraire to 1
        self.lam = pd.Series(vec, index=self.assets)

        # l0 pins E[S] = 0 on the estimation (weekly) sample, matching the spec's small constant.
        self.l0 = float(-(px_w[self.assets].to_numpy() @ vec).mean())
        return self

    def spread(self, prices: pd.DataFrame) -> pd.Series:
        return pd.Series(prices[self.assets].to_numpy() @ self.lam.to_numpy() + self.l0,
                         index=prices.index, name="S")

    def gross_notional(self, prices: pd.DataFrame) -> pd.Series:
        """G_t = |l0| + sum_k |l_k| F^k_t  (spec entry_logic)."""
        g = np.abs(self.lam.to_numpy()) @ prices[self.assets].to_numpy().T
        return pd.Series(np.abs(self.l0) + g, index=prices.index, name="G")


# --------------------------------------------------------------------------- Remark 2.1
def ar_to_ou(gamma: float, alpha: float, eta: float, delta: float = 1.0):
    """a-2309-00875 Remark 2.1, inverted.

    Forward map:  alpha = e^{-a d},  gamma = beta (1 - e^{-a d}),
                  eta   = xi sqrt[(1 - e^{-2 a d}) / (2 a)]
    Inverse:      a = -ln(alpha)/d,  beta = gamma/(1-alpha),  xi = eta sqrt(2a/(1-alpha^2))

    Returns (mu, theta, sigma) or None when alpha is outside (0,1), i.e. the regime admits no
    OU representation (explosive alpha>=1 or oscillatory alpha<=0). Caller decides the policy.
    """
    if not (0.0 < alpha < 1.0):
        return None
    a = -np.log(alpha) / delta
    if not np.isfinite(a) or a <= 0:
        return None
    beta = gamma / (1.0 - alpha)
    denom = 1.0 - alpha ** 2
    if denom <= 0:
        return None
    xi = eta * np.sqrt(2.0 * a / denom)
    if not (np.isfinite(beta) and np.isfinite(xi)) or xi <= 0:
        return None
    return float(a), float(beta), float(xi)          # (mu, theta, sigma)


# --------------------------------------------------------------------------- AR-HMM
@dataclass
class ARHMM:
    """S_{t+1} = gamma(X_t) + alpha(X_t) S_t + eta(X_t) z_t,  X_t in {0,...,N-1}.

    The regime at time t governs the t -> t+1 step, exactly as the spec writes it.
    Estimated by filter-based EM (Hamilton forward filter + Baum-Welch smoother).
    """
    n_states: int = 2
    ols_init_points: int = 20
    pi_11_init: float = 0.6
    pi_22_init: float = 0.5
    max_iter: int = 500
    tol: float = 1e-8
    # Exponential forgetting factor (discounted / exponentially-weighted EM). Observation s is
    # weighted rho^(t-s) in the M-step, so the window expands but the distant past fades smoothly.
    # rho = 1.0 recovers the plain expanding window. rho = 0.99863 <-> 504-bar (2y) half-life.
    decay: float = 1.0

    gamma: np.ndarray | None = None
    alpha: np.ndarray | None = None
    eta: np.ndarray | None = None
    Pi: np.ndarray | None = None
    pi0: np.ndarray | None = None
    loglik: float = np.nan
    n_iter: int = 0
    converged: bool = False

    # ---------------------------------------------------------------- init
    def _init_params(self, S: np.ndarray) -> None:
        n = self.n_states
        k = min(self.ols_init_points, len(S) - 1)
        x, y = S[:k], S[1:k + 1]
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        g0, a0 = float(coef[0]), float(coef[1])
        resid = y - A @ coef
        s0 = float(resid.std(ddof=2)) or float(np.std(np.diff(S)) or 1.0)

        # two regimes: same conditional mean, dispersed volatilities (standard MS-AR init)
        self.gamma = np.full(n, g0)
        self.alpha = np.full(n, np.clip(a0, -0.999, 0.999))
        self.eta = s0 * np.linspace(0.5, 1.5, n)

        Pi = np.full((n, n), np.nan)
        if n == 2:
            Pi = np.array([[self.pi_11_init, 1.0 - self.pi_11_init],
                           [1.0 - self.pi_22_init, self.pi_22_init]])
        else:
            Pi = np.full((n, n), (1.0 - 0.6) / (n - 1))
            np.fill_diagonal(Pi, 0.6)
        self.Pi = Pi
        self.pi0 = np.full(n, 1.0 / n)

    # ---------------------------------------------------------------- densities
    def _dens(self, S: np.ndarray) -> np.ndarray:
        """p(S_{t+1} | X_t = i, S_t) for t = 0..T-2  ->  (T-1, n) matrix."""
        x, y = S[:-1, None], S[1:, None]
        mu = self.gamma[None, :] + self.alpha[None, :] * x
        sd = self.eta[None, :]
        z = (y - mu) / sd
        return np.exp(-0.5 * z * z) / (sd * np.sqrt(2.0 * np.pi))

    # ---------------------------------------------------------------- filter
    def filter(self, S: np.ndarray):
        """Hamilton forward filter.

        Returns (xi_filt, loglik) where xi_filt[t] = P(X_t = . | S_0..S_{t+1}) for the
        n_steps = len(S)-1 transitions actually observed.
        """
        dens = self._dens(S)
        T = dens.shape[0]
        xi_filt = np.zeros((T, self.n_states))
        pred = self.pi0.copy()
        ll = 0.0
        for t in range(T):
            num = pred * dens[t]
            s = num.sum()
            if s <= 0 or not np.isfinite(s):
                num = np.full(self.n_states, 1.0 / self.n_states)
                s = 1.0
            else:
                ll += np.log(s)
            xi_filt[t] = num / s
            pred = xi_filt[t] @ self.Pi
        return xi_filt, float(ll)

    # ---------------------------------------------------------------- EM
    def fit(self, S: np.ndarray) -> "ARHMM":
        S = np.asarray(S, float)
        if np.isnan(S).any():
            raise ValueError("ARHMM.fit: S contains NaN")
        self._init_params(S)
        n = self.n_states
        prev_ll = -np.inf

        for it in range(1, self.max_iter + 1):
            dens = self._dens(S)
            T = dens.shape[0]

            # --- forward
            xi_f = np.zeros((T, n))
            pred_store = np.zeros((T, n))
            pred = self.pi0.copy()
            ll = 0.0
            for t in range(T):
                pred_store[t] = pred
                num = pred * dens[t]
                s = num.sum()
                if s <= 0 or not np.isfinite(s):
                    num, s = np.full(n, 1.0 / n), 1.0
                else:
                    ll += np.log(s)
                xi_f[t] = num / s
                pred = xi_f[t] @ self.Pi

            # --- backward (Kim smoother)
            xi_s = np.zeros((T, n))
            xi_s[-1] = xi_f[-1]
            joint = np.zeros((T - 1, n, n))
            for t in range(T - 2, -1, -1):
                pr = pred_store[t + 1]
                ratio = np.where(pr > 0, xi_s[t + 1] / np.where(pr > 0, pr, 1.0), 0.0)
                j = xi_f[t][:, None] * self.Pi * ratio[None, :]
                joint[t] = j
                xi_s[t] = j.sum(axis=1)
                tot = xi_s[t].sum()
                if tot > 0:
                    xi_s[t] /= tot

            # --- exponential forgetting: age weight rho^(T-1-t), newest observation weight 1
            if self.decay >= 1.0:
                age = np.ones(T)
            else:
                age = self.decay ** np.arange(T - 1, -1, -1, dtype=float)

            # --- M-step: WLS per regime on (S_t -> S_{t+1})
            x, y = S[:-1], S[1:]
            A = np.column_stack([np.ones_like(x), x])
            for i in range(n):
                w = xi_s[:, i] * age
                sw = w.sum()
                if sw < 1e-8:
                    continue
                Aw = A * w[:, None]
                lhs, rhs = A.T @ Aw, Aw.T @ y
                try:
                    coef = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    coef, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
                self.gamma[i], self.alpha[i] = float(coef[0]), float(coef[1])
                resid = y - A @ coef
                self.eta[i] = float(np.sqrt(max((w * resid ** 2).sum() / sw, 1e-14)))

            # --- M-step: transitions (same age weighting; joint[t] is the t -> t+1 transition)
            num = (joint * age[:T - 1, None, None]).sum(axis=0)
            self.Pi = num / np.clip(num.sum(axis=1, keepdims=True), 1e-300, None)
            self.pi0 = xi_s[0] / xi_s[0].sum()

            self.loglik, self.n_iter = float(ll), it
            if np.isfinite(prev_ll) and abs(ll - prev_ll) < self.tol * (1.0 + abs(prev_ll)):
                self.converged = True
                break
            prev_ll = ll

        self._order_by_persistence()
        return self

    def _order_by_persistence(self) -> None:
        """Label regimes by mean-reversion speed: state 0 = faster reverting (smaller alpha)."""
        order = np.argsort(self.alpha)
        if list(order) == list(range(self.n_states)):
            return
        self.gamma, self.alpha, self.eta = self.gamma[order], self.alpha[order], self.eta[order]
        self.Pi = self.Pi[np.ix_(order, order)]
        self.pi0 = self.pi0[order]

    # ---------------------------------------------------------------- helpers
    def ergodic(self) -> np.ndarray:
        w, v = np.linalg.eig(self.Pi.T)
        k = int(np.argmin(np.abs(w - 1.0)))
        p = np.real(v[:, k])
        return p / p.sum()

    def ou_params(self, delta: float = 1.0):
        """Remark 2.1 map applied per regime. Entry is None where no OU exists."""
        return [ar_to_ou(float(self.gamma[i]), float(self.alpha[i]), float(self.eta[i]), delta)
                for i in range(self.n_states)]

    def predict_interval(self, s_prev: float, state: int, q: float):
        """PredI one-step forecast interval: E +/- |q_{a/2}| sqrt(Var)."""
        m = float(self.gamma[state] + self.alpha[state] * s_prev)
        sd = float(self.eta[state])
        return m, sd, m - q * sd, m + q * sd

    def half_life(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((self.alpha > 0) & (self.alpha < 1),
                            np.log(2.0) / -np.log(np.clip(self.alpha, 1e-12, None)), np.inf)
