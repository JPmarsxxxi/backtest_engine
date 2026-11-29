"""Garleanu-Pedersen (2013 J.Finance) DYNAMIC cost-aware trading -- the actual paper, not the static cousin.

Implements the closed-form optimal dynamic policy (roadmap item #1, dynamic half). Returns are predictable
by mean-reverting factors:  E_t[r_{t+1}] = B f_t ,  f_{t+1} = (I-Phi) f_t + eps  (Phi = alpha-decay speeds).

Optimal policy (Prop 2, eq 7):   x_t = x_{t-1} + M_rate (aim_t - x_{t-1}),   M_rate = Lambda^{-1} Axx
              aim (Prop 2, eq 8): aim_t = Axx^{-1} Axf f_t
where Axx, Axf solve the value-function restriction equations (paper eqs E.4, E.5):
   -(1/rbar) Axx = Lbar (gS + Lbar + Axx)^{-1} Lbar - Lbar           (E.4)   rbar=1-rho, Lbar=Lambda/rbar
    (1/rbar) Axf = Lbar (gS + Lbar + Axx)^{-1} (B + Axf(I-Phi))      (E.5)

Two principles the solution encodes (verified in gp_validate.py):
  (1) TRADE PARTIALLY toward the aim (rate a/lambda < 1).
  (2) AIM IN FRONT: weight slow-decay signals more, fast ones less (Prop 4, eq 15).
"""
import numpy as np
from numpy.linalg import inv, solve


def solve_gp(Sigma, Lam, B, Phi, gamma, rho, iters=5000, tol=1e-13):
    """Solve the GP value-function coefficients for general Lambda. Returns dict with Axx, Axf, M_rate, aim()."""
    Sigma, Lam, B, Phi = map(lambda M: np.asarray(M, float), (Sigma, Lam, B, Phi))
    S = Sigma.shape[0]
    K = B.shape[1]
    rbar = 1.0 - rho
    Lbar = Lam / rbar
    gS = gamma * Sigma

    # ---- fixed point for Axx (E.4), rearranged: Axx = rbar * Lbar (gS+Lbar+Axx)^{-1} (gS+Axx) ----
    Axx = gS.copy()
    for _ in range(iters):
        M = gS + Lbar + Axx
        new = rbar * (Lbar @ inv(M) @ (gS + Axx))
        new = 0.5 * (new + new.T)
        if np.max(np.abs(new - Axx)) < tol:
            Axx = new
            break
        Axx = new
    M = gS + Lbar + Axx
    P = Lbar @ inv(M)                                   # E.5:  Axf = rbar P B + rbar P Axf (I-Phi)

    # ---- solve Sylvester for Axf via vec:  [I - ((I-Phi)^T (x) rbar P)] vec(Axf) = rbar vec(P B) ----
    ImPhi = np.eye(K) - Phi
    A = np.eye(S * K) - np.kron(ImPhi.T, rbar * P)
    rhs = (rbar * (P @ B)).flatten('F')                 # column-major vec
    Axf = solve(A, rhs).reshape(S, K, order='F')

    M_rate = inv(Lam) @ Axx
    aim_mat = inv(Axx) @ Axf                            # aim_t = aim_mat @ f_t
    return dict(Axx=Axx, Axf=Axf, M_rate=M_rate, aim_mat=aim_mat,
                markowitz_mat=inv(gS) @ B)              # Markowitz_t = (gS)^{-1} B f_t


def scalar_a(gamma, lam, rho):
    """Closed-form trading-rate scalar a for Lambda=lam*Sigma (paper eq E.17)."""
    rbar = 1 - rho
    lbar = lam / rbar
    b = gamma + lbar * rho
    return (np.sqrt(b * b + 4 * gamma * lam) - b) / 2.0
