"""Sequential Monte Carlo p-value (Besag & Clifford 1991, Biometrika 78(2), 301-304, section 2).

The closed scheme: draw null statistics one at a time and stop as soon as h of them are at least the observed value,
declaring p = h / l (l = draws so far). If that has not happened after `max_draws` (their n - 1) draws, stop anyway
and declare p = (g + 1) / (max_draws + 1), g the count at least the observed value, "precisely as in the fixed sample
size case". Under the null the p-value is a uniform variable rounded up to the nearest support point, so
pr(P <= a) = a for every support point a (exact). Their suggestion: "h = 10 or 20 will be adequate for most practical
purposes".

Ties: a draw counts when it is at least the observed value. With ties this reports the upper end h/l^- of the range
Besag & Clifford give for discrete statistics (the conservative end).
Error: when stopped at h, the standard error is about p / sqrt(h) (their section 2: with h = c^-2 the estimate of p has
a standard error about c times p; h = 16 gives 25%). When stopped at the cap, the fixed-size binomial error
sqrt(p(1-p)/m) applies, as for `mc_pvalue`.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .errors import Estimate, mc_pvalue_se
from .failures import CheckFailure, RepetitionFailed

STOPPED_AT_H = "stopped: h draws at least the observed value"
CAP_REACHED = "cap reached"


def sequential_pvalue(draw_stat: Callable[[np.random.Generator], float], observed: float, *, h: int,
                      max_draws: int, rng_stream: Callable[[int], np.random.Generator]) -> Estimate:
    """Besag-Clifford closed sequential p-value (large statistic = evidence against the null).

    `draw_stat(rng)` returns one null statistic; draw k uses `rng_stream(k)` (for example
    `lambda k: stream(seed, namespace, k)`), so every draw can be replayed. A draw that raises `RepetitionFailed`
    is kept out and counted (E8); the p-value is then over the draws that succeeded, and the method says how many
    failed. `n` is the number of successful draws. The method text carries the stop reason.
    """
    if not (isinstance(h, (int, np.integer)) and h >= 1):
        raise CheckFailure("E7", "h must be a whole number of at least 1.", h, "for example 10 (Besag-Clifford)")
    if not (isinstance(max_draws, (int, np.integer)) and max_draws >= h):
        raise CheckFailure("E7", "The draw cap must be a whole number of at least h.", (max_draws, h), ">= h")
    if observed is None or not math.isfinite(float(observed)):
        raise CheckFailure("E1", "The observed statistic must be finite.", observed, "a finite number")
    observed = float(observed)
    exceed, drawn, failed, k = 0, 0, [], 0
    while drawn < max_draws:
        try:
            value = float(draw_stat(rng_stream(k)))
        except RepetitionFailed as exc:
            failed.append({"k": k, "reason": exc.message})
            k += 1
            if len(failed) > max_draws:
                raise CheckFailure("E8", "More failed draws than the cap; the null cannot be drawn.",
                                   failed[:5], "draws that succeed") from exc
            continue
        k += 1
        if not math.isfinite(value):
            failed.append({"k": k - 1, "reason": "infinite or NaN statistic"})
            if len(failed) > max_draws:
                raise CheckFailure("E8", "More failed draws than the cap; the null cannot be drawn.",
                                   failed[:5], "finite statistics")
            continue
        drawn += 1
        exceed += value >= observed
        if exceed == h:
            p = h / drawn
            return Estimate("p_value", p, p / math.sqrt(h), None, None, None, drawn, "ok",
                            _method(STOPPED_AT_H, h, max_draws, exceed, failed))
    p = (exceed + 1) / (max_draws + 1)
    return Estimate("p_value", p, mc_pvalue_se(p, max_draws), None, None, None, drawn, "ok",
                    _method(CAP_REACHED, h, max_draws, exceed, failed))


def _method(reason: str, h: int, max_draws: int, exceed: int, failed: list) -> str:
    text = f"Besag-Clifford sequential (h={h}, cap={max_draws}): {reason}; {exceed} at least the observed value"
    if failed:
        text += f"; {len(failed)} failed draws kept out (E8), first k={failed[0]['k']}: {failed[0]['reason']}"
    return text


def sequential_support(h: int, max_draws: int) -> list[float]:
    """The values the closed scheme can return, smallest first: (g+1)/n for g < h, then h/l for l = n-1 .. h."""
    n = max_draws + 1
    return sorted({(g + 1) / n for g in range(h)} | {h / l for l in range(h, n)})


def sequential_expected_draws(h: int, max_draws: int) -> float:
    """Expected draws under the null: h + h * sum_{l=h+1}^{n-1} 1/l, n - 1 = max_draws (pr(L > l) = h/(l+1) for
    l >= h - 1, section 2). Their stated values: 55.5 for h = 10 and 97.7 for h = 20 at n = 1000."""
    return h + h * sum(1.0 / l for l in range(h + 1, max_draws + 1))
