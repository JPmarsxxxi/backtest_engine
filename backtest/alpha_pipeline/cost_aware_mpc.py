"""Skill 5d - Multi-period cost-aware trading (MPC). THE FUSION: Garleanu-Pedersen dynamic trajectory
(trade partially, aim in front) + per-side HOLDING cost (swap) that G-P's closed form cannot carry.

Boyd et al. cvxportfolio monograph, multi-period objective (Sec 5.2), with the holding cost of eq (2.4)
    phi_hold(w) = s^T (w)_-            (borrow on shorts; can be a credit; per-side here)
generalized to both sides, and the forecast r_hat_{t+k|t} = B (I-Phi)^k f_t (G-P factor decay -- the
"aim in front"). Receding horizon: plan x_0..x_{H-1}, EXECUTE x_0.

    max  sum_{k=0}^{H-1}  (1-rho)^{k+1} [ alpha_k . x_k - (gamma/2) x_k' Sigma x_k
                                          - ( cost_long . (x_k)+ + cost_short . (x_k)- ) ]
                        -  (1-rho)^k * (1/2) (x_k - x_{k-1})' Lam (x_k - x_{k-1})
    s.t. (per period) 1'x_k = 0 [opt],  ||x_k||_1 <= leverage [opt],  |x_k| <= cap [opt];   x_{-1} = w_prev

Discounting matches G-P eq (4): return/risk/holding at (1-rho)^{k+1}, trade cost at (1-rho)^k.

REDUCTIONS (its correctness proof -- see cost_aware_mpc_test.py):
  * H = 1, no trade cost                          -> cost_aware.run  (Boyd eq 4.2)
  * holding = 0, quadratic Lam, large H, uncon.   -> garleanu_pedersen first-step trade (closed form)
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp


def forecast_alpha(f, B, Phi, H: int) -> np.ndarray:
    """(H, n) forecast returns: alpha_k = B (I - Phi)^k f, for k = 0..H-1 (G-P factor decay)."""
    f = np.asarray(f, float)
    B = np.asarray(B, float)
    Phi = np.asarray(Phi, float)
    K = len(f)
    out = []
    fk = f.copy()
    ImPhi = np.eye(K) - Phi
    for _ in range(H):
        out.append(B @ fk)
        fk = ImPhi @ fk
    return np.asarray(out)


def run(alpha_forecast, Sigma, Lam=None, cost_long=None, cost_short=None, w_prev=None,
        gamma: float = 1.0, rho: float = 0.0, leverage=1.0, cap=None,
        dollar_neutral: bool = True, solver=None) -> np.ndarray:
    """Solve the H-period MPC and return the first-step weights x_0 to execute.

    alpha_forecast : (H, n) forecast returns for k = 0..H-1 (row 0 = current period).
    Lam : (n, n) quadratic trade-cost matrix (None -> no trade cost).
    cost_long / cost_short : (n,) per-period holding-cost drags (positive = pay, negative = credit).
    leverage / cap : None to disable that constraint (needed to match the unconstrained G-P closed form).
    """
    A = np.asarray(alpha_forecast, float)
    if A.ndim == 1:
        A = A[None, :]
    H, n = A.shape
    Sigma = np.asarray(Sigma, float)
    Sigma = 0.5 * (Sigma + Sigma.T)
    cL = np.zeros(n) if cost_long is None else np.asarray(cost_long, float)
    cS = np.zeros(n) if cost_short is None else np.asarray(cost_short, float)
    wp = np.zeros(n) if w_prev is None else np.asarray(w_prev, float)
    if Lam is not None:
        Lam = np.asarray(Lam, float)
        Lam = 0.5 * (Lam + Lam.T)

    X = [cp.Variable(n) for _ in range(H)]
    obj = 0
    cons = []
    prev = wp
    for k in range(H):
        dr = (1.0 - rho) ** (k + 1)                     # return / risk / holding
        dt = (1.0 - rho) ** k                            # trade cost (one power less, G-P eq 4)
        obj += dr * (A[k] @ X[k]
                     - 0.5 * gamma * cp.quad_form(X[k], cp.psd_wrap(Sigma))
                     - (cL @ cp.pos(X[k]) + cS @ cp.neg(X[k])))
        if Lam is not None:
            obj -= dt * 0.5 * cp.quad_form(X[k] - prev, cp.psd_wrap(Lam))
        if dollar_neutral:
            cons.append(cp.sum(X[k]) == 0)
        if leverage is not None:
            cons.append(cp.norm1(X[k]) <= leverage)
        if cap is not None:
            cons += [X[k] <= cap, X[k] >= -cap]
        prev = X[k]

    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver=solver)
    if X[0].value is None:
        raise RuntimeError(f"cost_aware_mpc.run: optimizer failed, status={prob.status}")
    return np.asarray(X[0].value).ravel()


def quick_test():
    from backtest.alpha_pipeline import cost_aware, garleanu_pedersen as gp

    # Reduction 1: H=1, no trade cost -> cost_aware.run (Boyd eq 4.2).
    rng = np.random.default_rng(0)
    n = 15
    alpha = rng.normal(0, 3e-4, n)
    beta = rng.normal(1, 0.3, n)
    Sigma = np.outer(beta, beta) * 1e-4 + np.diag(np.full(n, 1e-4))
    cL = rng.exponential(1e-3, n)
    cS = rng.exponential(1e-3, n)
    w_sp = cost_aware.run(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=8.0, leverage=1.0)
    w_mpc = run(alpha[None, :], Sigma, Lam=None, cost_long=cL, cost_short=cS,
                gamma=8.0, rho=0.0, leverage=1.0, cap=1.0, dollar_neutral=True)
    r1 = float(np.max(np.abs(w_sp - w_mpc)))
    assert r1 < 1e-4, f"reduction 1 (H=1 == cost_aware) failed: {r1:.2e}"

    # Reduction 2: holding=0, quadratic Lam, large H, unconstrained -> G-P first-step trade.
    B = np.eye(2); Phi = np.diag([0.1, 0.4]); Sig2 = np.eye(2)
    gamma, rho, lam = 0.5, 0.05, 2.0
    sol = gp.run(Sig2, lam * Sig2, B, Phi, gamma, rho)
    f = np.array([1.0, 0.5]); w_prev = np.array([0.3, -0.2])
    x_gp = w_prev + sol['M_rate'] @ (sol['aim_mat'] @ f - w_prev)
    A = forecast_alpha(f, B, Phi, H=80)
    x_mpc = run(A, Sig2, Lam=lam * Sig2, w_prev=w_prev, gamma=gamma, rho=rho,
                leverage=None, cap=None, dollar_neutral=False)
    r2 = float(np.max(np.abs(x_gp - x_mpc)))
    assert r2 < 1e-3, f"reduction 2 (MPC == G-P first step) failed: {r2:.2e}"

    print("cost_aware_mpc.quick_test passed")
    print(f"  reduction 1 |MPC(H=1) - cost_aware| = {r1:.2e}")
    print(f"  reduction 2 |MPC(H=80) - G-P step|  = {r2:.2e}")


if __name__ == "__main__":
    quick_test()
