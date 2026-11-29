"""Generators for simulated markets (SPEC.md). Start with SKILL.md.

Every generator is a spec with stated settings and no defaults for judgement values; `fit` or
`direct` returns a fitted generator with a card, a fit record and `sample(rng, n_steps=...)`.
Importing this package runs nothing and touches no old code. `MonteCarloEngine` (engine.py) runs any strategy's
statistic over generated paths with the frozen generator selection.
"""
from .base import FitRefused, Fitted, REFUSALS, prepare, sample_paths, to_prices


def __getattr__(name):           # lazy: importing the package stays light (the engine pulls in the selection)
    if name == "MonteCarloEngine":
        from .engine import MonteCarloEngine
        return MonteCarloEngine
    raise AttributeError(name)


__all__ = ["FitRefused", "Fitted", "REFUSALS", "MonteCarloEngine", "prepare", "sample_paths", "to_prices"]
