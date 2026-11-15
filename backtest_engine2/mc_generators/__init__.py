"""Generators for simulated markets (SPEC.md). Start with SKILL.md.

Every generator is a spec with stated settings and no defaults for judgement values; `fit` or
`direct` returns a fitted generator with a card, a fit record and `sample(rng, n_steps=...)`.
Importing this package runs nothing and touches no old code.
"""
from .base import FitRefused, Fitted, REFUSALS, prepare, sample_paths, to_prices

__all__ = ["FitRefused", "Fitted", "REFUSALS", "prepare", "sample_paths", "to_prices"]
