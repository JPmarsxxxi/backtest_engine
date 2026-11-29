"""Cost-aware portfolio optimizer (finding-alphas methodology candidate, item #1 of the 2026-07-26 roadmap).

Single-period cost-aware weighting, the core of Garleanu-Pedersen / Boyd et al. (cvxportfolio). Maximizes

    alpha^T w  -  (gamma/2) w^T Sigma w  -  tc*|w - w_prev|  -  cost_long^T w+  -  cost_short^T w-

subject to  1^T w = 0 (dollar-neutral), sum|w| <= leverage, |w_i| <= cap.

cost_long / cost_short = per-side HOLDING cost (swap), POSITIVE daily drags (fraction/day paid to hold a
unit long / short). This term encodes the real FTMO per-side swap asymmetry (ftmo_specs.parquet).

Convex QP solved globally with cvxpy (OSQP/CLARABEL). This is the canonical Boyd-reference implementation.
"""
import numpy as np
import cvxpy as cp


def optimize(alpha, Sigma, cost_long=None, cost_short=None, w_prev=None,
             gamma=1.0, tc=0.0, leverage=1.0, cap=None, dollar_neutral=True,
             solver=None):
    """Return the cost-aware optimal weight vector. cost_long/cost_short are positive daily drags."""
    alpha = np.asarray(alpha, float)
    n = len(alpha)
    Sigma = np.asarray(Sigma, float)
    Sigma = 0.5 * (Sigma + Sigma.T)  # symmetrize for PSD quad_form
    cL = np.zeros(n) if cost_long is None else np.asarray(cost_long, float)
    cS = np.zeros(n) if cost_short is None else np.asarray(cost_short, float)
    wp = np.zeros(n) if w_prev is None else np.asarray(w_prev, float)
    cap = leverage if cap is None else cap

    w = cp.Variable(n)
    util = alpha @ w
    risk = 0.5 * gamma * cp.quad_form(w, cp.psd_wrap(Sigma))
    turn = tc * cp.norm1(w - wp)
    hold = cL @ cp.pos(w) + cS @ cp.neg(w)      # cp.pos=w+, cp.neg=w-

    cons = [cp.norm1(w) <= leverage, w <= cap, w >= -cap]
    if dollar_neutral:
        cons.append(cp.sum(w) == 0)

    prob = cp.Problem(cp.Maximize(util - risk - turn - hold), cons)
    prob.solve(solver=solver)
    if w.value is None:
        raise RuntimeError(f"optimizer failed: status={prob.status}")
    return np.asarray(w.value).ravel()


def holding_cost(w, cost_long, cost_short):
    """Realized daily holding-cost drag actually paid for holding book w (positive number)."""
    w = np.asarray(w, float)
    cL = np.asarray(cost_long, float)
    cS = np.asarray(cost_short, float)
    return (cL * np.clip(w, 0, None) + cS * np.clip(-w, 0, None)).sum()
