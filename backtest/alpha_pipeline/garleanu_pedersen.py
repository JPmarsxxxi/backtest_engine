"""Skill 5c - Garleanu-Pedersen (2013 J.Finance) DYNAMIC cost-aware trading.

The multi-period sibling of ``cost_aware`` (which is single-period). Returns are predictable by
mean-reverting factors:  E_t[r_{t+1}] = B f_t ,  f_{t+1} = (I - Phi) f_t + eps  (Phi = alpha-decay speeds).

Optimal policy (Prop 2, eq 7):   x_t = x_{t-1} + M_rate (aim_t - x_{t-1}),   M_rate = Lambda^{-1} Axx
              aim (Prop 2, eq 8): aim_t = Axx^{-1} Axf f_t
where Axx, Axf solve the value-function restriction equations (paper eqs E.4, E.5):
   -(1/rbar) Axx = Lbar (gS + Lbar + Axx)^{-1} Lbar - Lbar          (E.4)   rbar=1-rho, Lbar=Lambda/rbar
    (1/rbar) Axf = Lbar (gS + Lbar + Axx)^{-1} (B + Axf(I-Phi))     (E.5)

Two principles it encodes: (1) trade PARTIALLY toward the aim (rate a/lambda < 1);
(2) AIM IN FRONT -- weight slow-decay signals more, fast ones less (Prop 4, eq 15).
Handles TURNOVER cost over time (Lambda); the per-side HOLDING cost (swap) is ``cost_aware``'s job.
"""
from __future__ import annotations

import numpy as np
from numpy.linalg import inv, solve


def run(Sigma, Lam, B, Phi, gamma, rho, iters: int = 5000, tol: float = 1e-13) -> dict:
    """Solve the GP value-function coefficients for general Lambda.

    Returns dict with Axx, Axf, M_rate (trading-rate matrix), aim_mat (aim_t = aim_mat @ f_t),
    and markowitz_mat (frictionless target = markowitz_mat @ f_t).
    """
    Sigma, Lam, B, Phi = map(lambda M: np.asarray(M, float), (Sigma, Lam, B, Phi))
    S, K = Sigma.shape[0], B.shape[1]
    rbar = 1.0 - rho
    Lbar = Lam / rbar
    gS = gamma * Sigma

    Axx = gS.copy()                                  # fixed point for Axx (E.4)
    for _ in range(iters):
        M = gS + Lbar + Axx
        new = rbar * (Lbar @ inv(M) @ (gS + Axx))
        new = 0.5 * (new + new.T)
        if np.max(np.abs(new - Axx)) < tol:
            Axx = new
            break
        Axx = new
    M = gS + Lbar + Axx
    P = Lbar @ inv(M)                                # E.5:  Axf = rbar P B + rbar P Axf (I-Phi)
    ImPhi = np.eye(K) - Phi
    A = np.eye(S * K) - np.kron(ImPhi.T, rbar * P)   # vec-solve the Sylvester equation
    Axf = solve(A, (rbar * (P @ B)).flatten('F')).reshape(S, K, order='F')

    return dict(Axx=Axx, Axf=Axf, M_rate=inv(Lam) @ Axx,
                aim_mat=inv(Axx) @ Axf, markowitz_mat=inv(gS) @ B)


def scalar_a(gamma, lam, rho) -> float:
    """Closed-form trading-rate scalar a for Lambda = lam*Sigma (paper eq E.17)."""
    rbar = 1 - rho
    b = gamma + (lam / rbar) * rho
    return (np.sqrt(b * b + 4 * gamma * lam) - b) / 2.0


def quick_test():
    # Paper Footnote-7 example: reproduce a, trading rate, Prop-4 scaling; general solver == closed form.
    B = np.eye(2); Phi = np.diag([0.1, 0.4]); Sigma = np.eye(2)
    gamma, rho, lam = 0.5, 0.05, 2.0
    a = scalar_a(gamma, lam, rho)
    assert abs(a - 0.7422) < 1e-3, f"scalar a off: {a}"
    assert 0 < a / lam < 1, "trading rate not in (0,1)"
    scale = 1.0 / (1.0 + np.diag(Phi) * a / gamma)
    assert scale[0] > scale[1], "slow signal not weighted more than fast"

    sol = run(Sigma, lam * Sigma, B, Phi, gamma, rho)
    assert np.max(np.abs(sol['M_rate'] - (a / lam) * np.eye(2))) < 1e-8, "M_rate != (a/l)I"
    aim_closed = inv(gamma * Sigma) @ B @ np.diag(scale)
    assert np.max(np.abs(sol['aim_mat'] - aim_closed)) < 1e-8, "aim_mat != Prop-4 closed form"

    print("garleanu_pedersen.quick_test passed")
    print(f"  a={a:.4f}  rate a/l={a/lam:.4f}  Prop-4 scaling slow {scale[0]:.3f} > fast {scale[1]:.3f}")


if __name__ == "__main__":
    quick_test()
