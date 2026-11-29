import numpy as np

from backtest.alpha_pipeline import garleanu_pedersen as gp


def test_quick_test_passes():
    gp.quick_test()


def test_comparative_statics():
    # trading rate falls with transaction cost, rises with risk aversion (Prop 2)
    r_lam = [gp.scalar_a(0.5, lam, 0.05) / lam for lam in (0.5, 2.0, 8.0)]
    assert r_lam[0] > r_lam[1] > r_lam[2]
    r_g = [gp.scalar_a(g, 2.0, 0.05) / 2.0 for g in (0.2, 0.5, 1.0)]
    assert r_g[0] < r_g[1] < r_g[2]


def test_general_solver_matches_closed_form():
    B = np.eye(2); Phi = np.diag([0.1, 0.4]); Sigma = np.eye(2)
    gamma, rho, lam = 0.5, 0.05, 2.0
    a = gp.scalar_a(gamma, lam, rho)
    sol = gp.run(Sigma, lam * Sigma, B, Phi, gamma, rho)
    assert np.max(np.abs(sol['M_rate'] - (a / lam) * np.eye(2))) < 1e-8


def test_gp_beats_naive_full_jump_net_of_cost():
    rng = np.random.default_rng(11)
    B = np.eye(2); Phi = np.diag([0.1, 0.4]); Sigma = np.eye(2)
    gamma, rho, lam = 0.5, 0.05, 2.0
    Lam = lam * Sigma
    sol = gp.run(Sigma, Lam, B, Phi, gamma, rho)
    mark, rate, aim = sol['markowitz_mat'], sol['M_rate'], sol['aim_mat']
    T = 40000
    phi = np.diag(Phi); sd = np.sqrt(1 - (1 - phi) ** 2); f = np.zeros(2)
    xg = np.zeros(2); xn = np.zeros(2); og = []; on = []
    for _ in range(T):
        tg = xg + rate @ (aim @ f - xg)
        tn = mark @ f
        r = B @ f + rng.multivariate_normal(np.zeros(2), Sigma)
        for x0, xnew, acc in [(xg, tg, og), (xn, tn, on)]:
            dx = xnew - x0
            acc.append(xnew @ r - 0.5 * dx @ Lam @ dx - 0.5 * gamma * xnew @ Sigma @ xnew)
        xg, xn = tg, tn
        f = (np.eye(2) - Phi) @ f + sd * rng.standard_normal(2)
    assert np.mean(og) > np.mean(on)   # dynamic GP beats naive full-jump on the risk-adj net objective
