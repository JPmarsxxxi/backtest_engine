"""Skill 5b - Cost-aware weighting (portfolio construction net of per-side holding cost).

Turns a cross-sectional signal into optimal weights given costs -- instead of the naive rank->weights
adapter. The construction analogue of Garleanu-Pedersen (2013) / Boyd et al. (cvxportfolio). Single-period
convex QP:

    max_w  alpha . w  -  (gamma/2) w' Sigma w  -  tc*|w - w_prev|  -  cost_long . w+  -  cost_short . w-
    s.t.   1'w = 0 (dollar-neutral),   ||w||_1 <= leverage,   |w_i| <= cap

``cost_long`` / ``cost_short`` are per-period holding-COST vectors (positive = drag; a negative value =
a credit, e.g. earning positive swap). Get them from the engine's ``Swap`` cost model via
``costs_from_swap(swap, index, periods_per_year)`` so the optimizer weights on EXACTLY the swap the
backtest charges (single source of truth, no parallel cost system).

LESSON (validated on live data, alpha log #036c): optimization WITHOUT the cost term can be WORSE than
equal-weight -- it concentrates into the high-carry = high-swap names. Only COST-AWARE weighting reliably
helps; on the killed FX-carry book it flipped cost-blind -0.50 -> cost-aware +0.26 net Sharpe.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp


def run(alpha, Sigma, cost_long=None, cost_short=None, w_prev=None,
        gamma: float = 1.0, tc: float = 0.0, leverage: float = 1.0, cap=None,
        dollar_neutral: bool = True, solver=None) -> np.ndarray:
    """Return the cost-aware optimal weight vector (convex QP, solved globally with cvxpy).

    Parameters
    ----------
    alpha : (n,) expected per-period returns.
    Sigma : (n, n) return covariance (symmetrized internally; PSD-wrapped).
    cost_long, cost_short : (n,) per-period holding-cost drags on long / short holdings
        (positive = pay, negative = credit). None -> cost-blind (0).
    w_prev : (n,) previous weights for the turnover term (None -> 0).
    gamma : risk aversion.  tc : proportional turnover cost.  leverage : L1 cap.
    cap : per-name |w| bound (default = leverage).  dollar_neutral : enforce 1'w = 0.
    """
    alpha = np.asarray(alpha, float)
    n = len(alpha)
    Sigma = np.asarray(Sigma, float)
    Sigma = 0.5 * (Sigma + Sigma.T)
    cL = np.zeros(n) if cost_long is None else np.asarray(cost_long, float)
    cS = np.zeros(n) if cost_short is None else np.asarray(cost_short, float)
    wp = np.zeros(n) if w_prev is None else np.asarray(w_prev, float)
    cap = leverage if cap is None else cap

    w = cp.Variable(n)
    util = alpha @ w
    risk = 0.5 * gamma * cp.quad_form(w, cp.psd_wrap(Sigma))
    turn = tc * cp.norm1(w - wp)
    hold = cL @ cp.pos(w) + cS @ cp.neg(w)          # cp.pos = w+, cp.neg = w-
    cons = [cp.norm1(w) <= leverage, w <= cap, w >= -cap]
    if dollar_neutral:
        cons.append(cp.sum(w) == 0)
    prob = cp.Problem(cp.Maximize(util - risk - turn - hold), cons)
    prob.solve(solver=solver)
    if w.value is None:
        raise RuntimeError(f"cost_aware.run: optimizer failed, status={prob.status}")
    return np.asarray(w.value).ravel()


def costs_from_swap(swap, index, periods_per_year: float):
    """Per-period holding-COST vectors (positive = drag) from an engine ``Swap`` model.

    ``swap.rate_vectors`` gives annual %/yr RECEIVED (negative = pay); the optimizer wants a per-period
    COST, so: cost = -received / 100 / periods_per_year.  Returns (cost_long, cost_short) arrays.
    """
    sl, ss = swap.rate_vectors(index)
    f = 1.0 / 100.0 / periods_per_year
    return -np.asarray(sl.values, float) * f, -np.asarray(ss.values, float) * f


def holding_cost_paid(w, cost_long, cost_short) -> float:
    """Realized per-period holding-cost drag for book ``w`` (positive = paid)."""
    w = np.asarray(w, float)
    cL = np.asarray(cost_long, float)
    cS = np.asarray(cost_short, float)
    return float((cL * np.clip(w, 0, None)).sum() + (cS * np.clip(-w, 0, None)).sum())


def quick_test():
    rng = np.random.default_rng(0)
    n = 20
    alpha = rng.normal(0, 3e-4, n)
    beta = rng.normal(1, 0.3, n)
    Sigma = np.outer(beta, beta) * 1e-4 + np.diag(np.full(n, 1e-4))

    # (1) zero-cost: cost-aware must equal cost-blind (nothing to tilt for).
    wb = run(alpha, Sigma, gamma=8.0)
    wc = run(alpha, Sigma, cost_long=np.zeros(n), cost_short=np.zeros(n), gamma=8.0)
    assert np.allclose(wb, wc, atol=1e-6), "zero-cost: cost-aware != cost-blind"

    # (2) rig ONE name absurdly expensive to short -> cost-aware must hold less of it short than blind.
    cL = np.zeros(n); cS = np.zeros(n); cS[5] = 5e-3
    wblind = run(alpha, Sigma, gamma=8.0)
    waware = run(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=8.0)
    short_blind = max(-wblind[5], 0.0); short_aware = max(-waware[5], 0.0)
    assert short_aware <= short_blind + 1e-9, "cost-aware did not reduce the expensive short"

    # (3) dispersed asymmetric cost -> cost-aware pays strictly less holding cost than blind.
    cL = rng.exponential(2e-3, n); cS = rng.exponential(2e-3, n)
    wblind = run(alpha, Sigma, gamma=8.0)
    waware = run(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=8.0)
    hc_blind = holding_cost_paid(wblind, cL, cS)
    hc_aware = holding_cost_paid(waware, cL, cS)
    assert hc_aware < hc_blind, "cost-aware did not lower the holding cost"

    print("cost_aware.quick_test passed")
    print(f"  zero-cost CA==CB: ok | expensive-short {short_blind:.4f}->{short_aware:.4f} | "
          f"holdcost {hc_blind:.2e}->{hc_aware:.2e}")


if __name__ == "__main__":
    quick_test()
