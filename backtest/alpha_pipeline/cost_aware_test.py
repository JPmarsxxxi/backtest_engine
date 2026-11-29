import numpy as np

from backtest.alpha_pipeline import cost_aware


def _world(seed=7, n=40, T=4000):
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, 3e-4, n)
    beta = rng.normal(1, 0.3, n)
    Sigma = np.outer(beta, beta) * 1e-4 + np.diag(np.full(n, 1e-4))
    f = rng.normal(0, 0.01, T)
    idio = rng.normal(0, 0.01, (T, n))
    R = f[:, None] * beta[None, :] + alpha[None, :] + idio
    cL = rng.exponential(0.10, n) / 252
    cS = rng.exponential(0.10, n) / 252
    return alpha, Sigma, R, cL, cS


def _sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)


def test_quick_test_passes():
    cost_aware.quick_test()


def test_zero_cost_equivalence():
    alpha, Sigma, R, cL, cS = _world()
    n = len(alpha)
    wb = cost_aware.run(alpha, Sigma, gamma=8.0)
    wc = cost_aware.run(alpha, Sigma, cost_long=np.zeros(n), cost_short=np.zeros(n), gamma=8.0)
    assert np.allclose(wb, wc, atol=1e-6)


def test_cost_aware_beats_cost_blind_net():
    alpha, Sigma, R, cL, cS = _world()
    wcb = cost_aware.run(alpha, Sigma, gamma=8.0)                                # cost-blind
    wca = cost_aware.run(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=8.0)   # cost-aware

    def net_sharpe(w):
        return _sharpe(R @ w - cost_aware.holding_cost_paid(w, cL, cS))

    assert net_sharpe(wca) > net_sharpe(wcb) + 0.3          # materially better net
    assert _sharpe(R @ wca) <= _sharpe(R @ wcb) + 1e-6      # signature: gives up gross for net


def test_costs_from_swap_wiring():
    # duck-typed Swap: rate_vectors -> annual %/yr received (neg = pay). Cost must be positive drag for a pay.
    class FakeSwap:
        def rate_vectors(self, index):
            import pandas as pd
            return pd.Series([-3.0, 5.0], index=index), pd.Series([0.0, -2.0], index=index)
    cL, cS = cost_aware.costs_from_swap(FakeSwap(), index=[0, 1], periods_per_year=252)
    assert cL[0] > 0        # pays 3%/yr long -> positive drag
    assert cL[1] < 0        # earns 5%/yr long -> credit (negative drag)
