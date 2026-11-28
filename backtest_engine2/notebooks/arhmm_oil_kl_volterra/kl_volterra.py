"""Kitapbayev-Leung (a-1701-00875) finite-horizon OU free boundaries via Volterra recursion.

Model      dX_t = mu (theta - X_t) dt + sigma dB_t   on [0, T],  discount r > 0
Driver     H(x) := mu*theta - (mu + r) x      so   d(e^{-rt} X_t) = e^{-rt}[H(X_t) dt + sigma dB]
           H(x) >= 0  <=>  x <= x* := mu*theta/(mu + r)

LONG-SHORT (hold the spread long, sell it back).  Exit boundary b^L, eq. (3.11):
    V(t,x) = E[e^{-r(T-t)} X_{T-t}] - I_upper(x, t),   I_upper := int_0^{T-t} e^{-ru} E[H(X_u) 1{X_u >= b^L(t+u)}] du
    value matching at x = b^L(t), V = x, terminal b^L(T) = x*.
    Optimal exit  zeta* = inf{ s : X_s >= b^L(t+s) }.

Entry boundary b^E, eq. (3.47).  The entry payoff is g = V - x, and in the exit-continuation
region (partial_t + L - r) g = -H(x); in the exit-stopping region it is 0.  Terminal g(T,.) = 0,
so the entry equation carries no terminal term:
    V(t, b^E(t)) - b^E(t) = int_0^{T-t} e^{-ru} E[H(X_u) 1{X_u <= b^E(t+u)}] du
    Optimal entry  = first time X_s <= b^E(t+s).

SHORT-LONG (a-1701 section 4) is the EXACT mirror, not an approximation: for Y := -X,
dY = mu(-theta - Y) dt + sigma dB', so the short problem is the long problem for an OU with
theta -> -theta, and b^{2,*}(t) = - b^{1,*}(t; theta -> -theta).  Flipping the boundary WITHOUT
also flipping theta is a bug; `short_boundaries` does both.

All boundaries are returned indexed by TIME-TO-HORIZON tau = T - t, on a uniform grid of
N_volterra + 1 points, entry [0] = terminal.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

SQRT2PI = math.sqrt(2.0 * math.pi)


@njit(cache=True, fastmath=False)
def _Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True, fastmath=False)
def _phi(x):
    return math.exp(-0.5 * x * x) / SQRT2PI


@njit(cache=True, fastmath=False)
def _mv(x0, u, mu, th, sg):
    """mean and sd of X_u | X_0 = x0."""
    e = math.exp(-mu * u)
    m = th + (x0 - th) * e
    v = sg * sg * (1.0 - math.exp(-2.0 * mu * u)) / (2.0 * mu)
    if v < 0.0:
        v = 0.0
    return m, math.sqrt(v)


@njit(cache=True, fastmath=False)
def _psi(x0, u, c, mu, th, sg, r, upper):
    """E[ H(X_u) 1{X_u >= c} ] (upper) or E[ H(X_u) 1{X_u <= c} ] (lower), X_0 = x0.

    H(x) = mu*th - (mu+r) x.  With X_u ~ N(m, sd^2) and z = (c-m)/sd:
        E[X 1{X>=c}] = m (1-Phi(z)) + sd phi(z)
        E[X 1{X<=c}] = m Phi(z)     - sd phi(z)
    """
    m, sd = _mv(x0, u, mu, th, sg)
    a = mu * th - (mu + r) * m
    if sd < 1e-13:                                    # u = 0: degenerate, X_u = x0
        h = mu * th - (mu + r) * x0
        if upper:
            return h if x0 >= c else 0.0
        return h if x0 <= c else 0.0
    z = (c - m) / sd
    if upper:
        return a * (1.0 - _Phi(z)) - (mu + r) * sd * _phi(z)
    return a * _Phi(z) + (mu + r) * sd * _phi(z)


# --------------------------------------------------------------------- exit boundary
@njit(cache=True, fastmath=False)
def _F_exit(y, j, B, h, mu, th, sg, r):
    """Residual of the exit value-matching equation at candidate boundary y, grid index j."""
    tau = j * h
    m, _ = _mv(y, tau, mu, th, sg)
    # u = 0 endpoint: the indicator 1{X_0 >= b(t)} is evaluated AT x = b(t) and is ambiguous.
    # Taking it as 1 makes the residual vanish identically for every y >= b (V == x holds exactly
    # in the stopping region), leaving no sign change to root-find on. The continuation-side
    # limit (0) is the standard Kim/Detemple convention and restores a unique crossing.
    acc = 0.0                                                           # u = 0, continuation side
    for i in range(1, j):
        u = i * h
        acc += math.exp(-r * u) * _psi(y, u, B[j - i], mu, th, sg, r, True)
    acc += 0.5 * math.exp(-r * tau) * _psi(y, tau, B[0], mu, th, sg, r, True)
    return y - math.exp(-r * tau) * m + h * acc


@njit(cache=True, fastmath=False)
def solve_exit_boundary(mu, th, sg, r, T, N):
    """b^L on tau = T-t grid. B[0] = x*, non-decreasing in tau.

    Root-find per step: geometric bracket seeded at the previous step's value (the boundary is
    smooth in tau, so B[j-1] is a good start), then bisection. Degenerate cases where no root
    exists above x* -- e.g. theta = 0, where immediate exit is optimal for all x > x* -- correctly
    return B[j] = B[j-1] = x*.
    """
    h = T / N
    xstar = mu * th / (mu + r)
    B = np.empty(N + 1)
    B[0] = xstar
    s = sg / math.sqrt(2.0 * mu)                    # stationary sd, the natural length scale
    for j in range(1, N + 1):
        lo = B[j - 1]
        f_lo = _F_exit(lo, j, B, h, mu, th, sg, r)
        if f_lo > 0.0:                              # already past the root; boundary is flat here
            B[j] = lo
            continue
        step = max(s * 1e-4, 1e-12)
        hi = lo
        found = False
        for _ in range(60):                         # geometric expansion, not a fixed-step scan
            hi = lo + step
            if _F_exit(hi, j, B, h, mu, th, sg, r) >= 0.0:
                found = True
                break
            step *= 1.6
            if step > 40.0 * s:
                break
        if not found:
            B[j] = B[j - 1]
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _F_exit(mid, j, B, h, mu, th, sg, r) < 0.0:
                lo = mid
            else:
                hi = mid
        B[j] = 0.5 * (lo + hi)
    return B


@njit(cache=True, fastmath=False)
def value_exit(y, j, B, h, mu, th, sg, r):
    """V(tau_j, y) from the EEP representation, for any y (not just on the boundary)."""
    tau = j * h
    m, _ = _mv(y, tau, mu, th, sg)
    if j == 0:
        return y
    acc = 0.5 * _psi(y, 0.0, B[j], mu, th, sg, r, True)
    for i in range(1, j):
        u = i * h
        acc += math.exp(-r * u) * _psi(y, u, B[j - i], mu, th, sg, r, True)
    acc += 0.5 * math.exp(-r * tau) * _psi(y, tau, B[0], mu, th, sg, r, True)
    return math.exp(-r * tau) * m - h * acc


# --------------------------------------------------------------------- entry boundary
@njit(cache=True, fastmath=False)
def _F_entry(y, j, E, B, h, mu, th, sg, r):
    """Residual of the entry value-matching equation:  V - y - int(...) = 0."""
    tau = j * h
    acc = 0.0                                                           # u = 0, continuation side
    for i in range(1, j):
        u = i * h
        acc += math.exp(-r * u) * _psi(y, u, E[j - i], mu, th, sg, r, False)
    acc += 0.5 * math.exp(-r * tau) * _psi(y, tau, E[0], mu, th, sg, r, False)
    return value_exit(y, j, B, h, mu, th, sg, r) - y - h * acc


@njit(cache=True, fastmath=False)
def solve_entry_boundary(mu, th, sg, r, T, N, B):
    """b^E on tau = T-t grid. E[0] = x*, non-increasing in tau, E <= x* <= B."""
    h = T / N
    xstar = mu * th / (mu + r)
    E = np.empty(N + 1)
    E[0] = xstar
    s = sg / math.sqrt(2.0 * mu)
    for j in range(1, N + 1):
        hi = E[j - 1]
        if _F_entry(hi, j, E, B, h, mu, th, sg, r) < 0.0:
            E[j] = hi
            continue
        step = max(s * 1e-4, 1e-12)
        lo = hi
        found = False
        for _ in range(60):                         # geometric expansion downward
            lo = hi - step
            if _F_entry(lo, j, E, B, h, mu, th, sg, r) <= 0.0:
                found = True
                break
            step *= 1.6
            if step > 40.0 * s:
                break
        if not found:
            E[j] = E[j - 1]
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _F_entry(mid, j, E, B, h, mu, th, sg, r) > 0.0:
                hi = mid
            else:
                lo = mid
        E[j] = 0.5 * (lo + hi)
    return E


# --------------------------------------------------------------------- public API
def long_boundaries(mu, th, sg, r, T, N):
    """(b^{1,E}, b^{1,L}) for a LONG-SHORT trade, indexed by tau = T - t."""
    B = solve_exit_boundary(mu, th, sg, r, T, N)
    E = solve_entry_boundary(mu, th, sg, r, T, N, B)
    return E, B


def short_boundaries(mu, th, sg, r, T, N):
    """(b^{2,E}, b^{2,L}) for a SHORT-LONG trade (a-1701 section 4).

    Exact mirror: solve the long problem for Y = -X, i.e. theta -> -theta, then negate.
    Entry when X >= b^{2,E}; exit when X <= b^{2,L}.
    """
    E_y, B_y = long_boundaries(mu, -th, sg, r, T, N)
    return -E_y, -B_y


@njit(cache=True, fastmath=False)
def mc_exit_value(x0, B, h, mu, th, sg, r, n_paths, n_sub, seed):
    """Monte-Carlo E[e^{-r zeta} X_zeta] under the stopping rule 'exit when X >= B(tau)'.

    Simulates the exact OU transition on a sub-grid `n_sub` times finer than the boundary grid,
    so the discrete-monitoring bias of the check itself is small. This is the validation that
    actually catches a sign error: the computed boundary must beat every constant threshold.
    """
    np.random.seed(seed)
    N = len(B) - 1
    dt = h / n_sub
    e = math.exp(-mu * dt)
    sd = sg * math.sqrt((1.0 - math.exp(-2.0 * mu * dt)) / (2.0 * mu))
    tot = 0.0
    for p in range(n_paths):
        x = x0
        payoff = 0.0
        done = False
        for j in range(N, 0, -1):                   # tau decreasing from N*h to 0
            for k in range(n_sub):
                x = th + (x - th) * e + sd * np.random.standard_normal()
                frac = (k + 1.0) / n_sub
                tau_now = (j - frac) * h
                idx = int(tau_now / h + 0.5)
                if idx < 0:
                    idx = 0
                if idx > N:
                    idx = N
                if x >= B[idx]:
                    elapsed = (N * h) - tau_now
                    payoff = math.exp(-r * elapsed) * x
                    done = True
                    break
            if done:
                break
        if not done:
            payoff = math.exp(-r * N * h) * x       # forced flat at horizon
        tot += payoff
    return tot / n_paths


@njit(cache=True, fastmath=False)
def mc_const_threshold_value(x0, level, N, h, mu, th, sg, r, n_paths, n_sub, seed):
    """Same simulation but stopping at a CONSTANT level -- the benchmark the boundary must beat."""
    B = np.full(N + 1, level)
    return mc_exit_value(x0, B, h, mu, th, sg, r, n_paths, n_sub, seed)
