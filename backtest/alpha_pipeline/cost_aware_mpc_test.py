import numpy as np

from backtest.alpha_pipeline import cost_aware, cost_aware_mpc as mpc
from backtest.alpha_pipeline import garleanu_pedersen as gp


def test_quick_test_passes():
    mpc.quick_test()


def test_reduction_1_matches_cost_aware():
    """H=1, no trade cost -> Boyd single-period (eq 4.2) == cost_aware.run."""
    rng = np.random.default_rng(1)
    n = 20
    alpha = rng.normal(0, 3e-4, n)
    beta = rng.normal(1, 0.3, n)
    Sigma = np.outer(beta, beta) * 1e-4 + np.diag(np.full(n, 1e-4))
    cL = rng.exponential(1e-3, n)
    cS = rng.exponential(1e-3, n)
    w_sp = cost_aware.run(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=8.0, leverage=1.0)
    w_mpc = mpc.run(alpha[None, :], Sigma, Lam=None, cost_long=cL, cost_short=cS,
                    gamma=8.0, rho=0.0, leverage=1.0, cap=1.0, dollar_neutral=True)
    assert np.max(np.abs(w_sp - w_mpc)) < 1e-4


def test_reduction_2_matches_gp_first_step():
    """holding=0, quadratic Lam, large H, unconstrained -> G-P closed-form first-step trade."""
    B = np.eye(2); Phi = np.diag([0.1, 0.4]); Sigma = np.eye(2)
    gamma, rho, lam = 0.5, 0.05, 2.0
    sol = gp.run(Sigma, lam * Sigma, B, Phi, gamma, rho)
    f = np.array([1.0, 0.5]); w_prev = np.array([0.3, -0.2])
    x_gp = w_prev + sol['M_rate'] @ (sol['aim_mat'] @ f - w_prev)
    A = mpc.forecast_alpha(f, B, Phi, H=80)
    x_mpc = mpc.run(A, Sigma, Lam=lam * Sigma, w_prev=w_prev, gamma=gamma, rho=rho,
                    leverage=None, cap=None, dollar_neutral=False)
    assert np.max(np.abs(x_gp - x_mpc)) < 1e-6      # exact to solver precision


def test_holding_cost_tilts_away_from_expensive():
    """With a leg made expensive to hold long, the MPC should hold less of it than the no-cost plan."""
    rng = np.random.default_rng(2)
    B = np.eye(3); Phi = np.diag([0.15, 0.15, 0.15]); Sigma = np.eye(3)
    f = np.array([1.0, 1.0, 1.0])
    A = mpc.forecast_alpha(f, B, Phi, H=20)
    Lam = 2.0 * Sigma
    cL = np.zeros(3); cS = np.zeros(3)
    x_free = mpc.run(A, Sigma, Lam=Lam, cost_long=cL, cost_short=cS, gamma=0.5, rho=0.05,
                     leverage=None, cap=None, dollar_neutral=False)
    cL2 = np.array([0.0, 0.0, 0.05])                 # asset 2 expensive to hold long
    x_cost = mpc.run(A, Sigma, Lam=Lam, cost_long=cL2, cost_short=cS, gamma=0.5, rho=0.05,
                     leverage=None, cap=None, dollar_neutral=False)
    assert x_cost[2] < x_free[2] - 1e-6              # long exposure to the expensive leg shrinks


def test_forecast_alpha_decay():
    """Forecast decays each step by (I - Phi); fast factor shrinks faster than slow."""
    B = np.eye(2); Phi = np.diag([0.1, 0.5]); f = np.array([1.0, 1.0])
    A = mpc.forecast_alpha(f, B, Phi, H=5)
    assert np.allclose(A[0], f)
    assert A[1, 0] > A[1, 1]                          # slow factor (phi=0.1) decays less than fast (0.5)
    assert A[4, 0] > A[4, 1] > 0
