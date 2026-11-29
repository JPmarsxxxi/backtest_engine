"""One stated-settings example per generator, for contract tests. Test fixtures only, never defaults."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .helpers import garch_series


@dataclass(frozen=True)
class Case:
    name: str
    make_spec: Callable[[], object]
    make_data: Callable[[np.random.Generator], np.ndarray]


def _normal(n: int, assets: int):
    return lambda rng: rng.standard_normal((n, assets)) * 0.01


def cases() -> list[Case]:
    from mc_generators.resample import BlockBootstrap, IidResample, Permutation
    out = [
        Case("iid_resample", IidResample, _normal(300, 3)),
        Case("permutation", Permutation, _normal(300, 3)),
        Case("block_bootstrap", lambda: BlockBootstrap(method="stationary", block_length=10), _normal(300, 3)),
    ]
    try:
        from mc_generators.gaussian import Gbm
        out.append(Case("gbm", lambda: Gbm(parameter_uncertainty="fixed", singular_covariance="refuse"),
                        _normal(300, 3)))
    except ImportError:
        pass
    try:
        from mc_generators.heavy import StudentT
        out.append(Case("student_t", lambda: StudentT(nu_rule="fit", nu=None, parameter_uncertainty="fixed"),
                        lambda rng: rng.standard_t(4, (600, 2)) * 0.01))
    except ImportError:
        pass
    try:
        from mc_generators.jumps import MertonJump
        out.append(Case("merton_jump", lambda: MertonJump(jump_dependence="independent", drift_form="log_drift",
                                                          parameter_uncertainty="fixed", singular_covariance="refuse"),
                        _jumpy))
    except ImportError:
        pass
    try:
        from mc_generators.garch import Garch
        out.append(Case("garch", lambda: Garch(mean="constant", asymmetry="off", innovation="normal", nu_rule=None,
                                               nu=None, start="unconditional", burn_in=500,
                                               parameter_uncertainty="fixed"),
                        lambda rng: garch_series(rng, 1500, assets=2) * 0.01))
    except ImportError:
        pass
    try:
        from mc_generators.dcc import Dcc
        out.append(Case("dcc", lambda: Dcc(mean="constant", asymmetry="off", innovation="normal", nu_rule=None,
                                           nu=None, start="unconditional", burn_in=500,
                                           parameter_uncertainty="fixed"),
                        _dcc_data))
    except ImportError:
        pass
    try:
        from mc_generators.regime import RegimeSwitch
        out.append(Case("regime_switch", lambda: RegimeSwitch(n_states=2, state_law="normal", nu=None, n_starts=4,
                                                              tolerance=1e-8, max_iter=500, start_rule="kmeans",
                                                              start_seed=11, initial_state="stationary",
                                                              parameter_uncertainty="fixed"),
                        _regime_data))
    except ImportError:
        pass
    try:
        from mc_generators.panels import PanelDateBlocks, PanelStockResample, PanelTwoWay
        out += [Case("panel_date_blocks", lambda: PanelDateBlocks(method="moving", block_length=12), _normal(120, 30)),
                Case("panel_stock_resample", PanelStockResample, _normal(120, 30)),
                Case("panel_two_way", PanelTwoWay, _normal(120, 30))]
    except ImportError:
        pass
    return out


def _jumpy(rng):
    n, assets = 2000, 2
    counts = rng.poisson(0.3, (n, assets))
    return (0.004 * rng.standard_normal((n, assets)) + counts * -0.01
            + np.sqrt(counts) * 0.02 * rng.standard_normal((n, assets)))


def _dcc_data(rng):
    from .helpers import correlated_garch
    return correlated_garch(rng, 1500, 0.5 + 0.4 * np.cos(2 * np.pi * np.arange(1500) / 200)) * 0.01


def _regime_data(rng):
    states = np.zeros(1500, dtype=int)
    for t in range(1, 1500):
        states[t] = states[t - 1] if rng.random() < (0.99, 0.97)[states[t - 1]] else 1 - states[t - 1]
    return np.where(states == 0, 0.007, 0.02) * rng.standard_normal(1500) + np.where(states == 0, 5e-4, -8e-4)
