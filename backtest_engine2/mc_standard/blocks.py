"""Chunk lengths for resampling dependent data (STANDARD.md G4-G7).

The Politis-White (2004) estimator with Patton, Politis and White's (2009) corrected
constant D_SB = 2 g^2(0), following those authors' published code (see suggest_block_length). The suggestion only informs the choice: the plan still states
the length (G7), and half and double are always reported.
"""
from __future__ import annotations

import math

import numpy as np

from .failures import CheckFailure

UNAVAILABLE = "unavailable"
_C = 2.0  # Politis-White footnote 3's recommended practical value for c.


def _lengths_from_sums(big_g: float, g_zero: float, n: int) -> dict:
    """b_SB = (2G^2/D_SB)^(1/3) N^(1/3), D_SB = 2g^2(0); b_CB uses D_CB = (4/3) g^2(0)."""
    d_sb, d_cb = 2 * g_zero**2, (4 / 3) * g_zero**2
    if d_sb <= 0:
        raise CheckFailure("G5", "Spectral density at zero is not positive, so no length can be "
                                 "suggested.", g_zero, "above 0")
    return {"stationary": (2 * big_g**2 / d_sb) ** (1 / 3) * n ** (1 / 3),
            "circular": (2 * big_g**2 / d_cb) ** (1 / 3) * n ** (1 / 3)}


def block_length_from_autocovariances(autocovariances, n: int) -> dict:
    """Theoretical optimal lengths from true autocovariances R(0), R(1), ... (Patton Table 1)."""
    r = np.asarray(autocovariances, dtype=float)
    lags = np.arange(r.size)
    big_g = 2 * float(np.sum(lags[1:] * r[1:]))
    g_zero = float(r[0] + 2 * np.sum(r[1:]))
    return _lengths_from_sums(big_g, g_zero, n)


def _lag_matrix(x: np.ndarray, lags: int) -> np.ndarray:
    """Rows t = lags..N-1, with columns x_t, x_(t-1), ..., x_(t-lags)."""
    return np.column_stack([x[lags - k:x.size - k] for k in range(lags + 1)])


def suggest_block_length(series) -> dict:
    """Suggest lengths from the data, as in the authors' corrected code (December 2007).

    Patton, Politis and White's tables come from their code, which sets out details the
    papers leave open. This follows the code, and tests/test_errors_and_blocks.py compares
    the result with Table 2:

    - m is the first lag j where lags j to j+K_N-1 are all inside c*sqrt(log10 N / N), with
      c = 2 and K_N = max(5, sqrt(log10 N)). If no group qualifies, m is the last lag outside.
    - M = 2m, capped at ceil(sqrt N) + K_N lags. With M = 0, both lengths are 1.
    - The flat-top lag-window of Politis-White 3.2 then gives G and g(0).
    - The result is capped at ceil(min(3 sqrt N, N/3)).
    """
    x = np.asarray(series, dtype=float).ravel()
    n = x.size
    if not np.all(np.isfinite(x)):
        raise CheckFailure("G5", "Series holds infinite or NaN values.", int(np.sum(~np.isfinite(x))), 0)
    k_n = max(5, math.ceil(math.sqrt(math.log10(max(n, 10)))))
    max_lag = math.ceil(math.sqrt(n)) + k_n
    if n < max_lag + 3:
        raise CheckFailure("G5", "Series is too short to suggest a chunk length.", n, f">= {max_lag + 3}")
    if np.ptp(x) == 0:
        raise CheckFailure("G5", "Series does not vary, so no length can be suggested.", 0.0, "> 0")
    rho = np.abs(np.corrcoef(_lag_matrix(x, max_lag), rowvar=False)[0, 1:])
    inside = rho < _C * math.sqrt(math.log10(n) / n)
    groups = [j + 1 for j in range(max_lag - k_n + 1) if inside[j:j + k_n].all()]
    if groups:
        m_hat = groups[0]
    else:
        m_hat = int(np.max(np.nonzero(~inside)[0])) + 1
    big_m = min(2 * m_hat, max_lag)
    cap = math.ceil(min(3 * math.sqrt(n), n / 3))
    covariances = np.cov(_lag_matrix(x, big_m), rowvar=False)[0]
    lags = np.arange(1, big_m + 1)
    t = lags / big_m
    window = np.where(t < 0.5, 1.0, 2 * (1 - t))
    big_g = 2 * float(np.sum(window * lags * covariances[1:]))
    g_zero = float(covariances[0] + 2 * np.sum(window * covariances[1:]))
    lengths = _lengths_from_sums(big_g, g_zero, n)
    return {"stationary": min(lengths["stationary"], cap), "circular": min(lengths["circular"], cap),
            "m_hat": m_hat, "M": big_m, "cap": cap, "n": n,
            "note": "A suggestion. The estimate is itself noisy (G7), so the plan states the length."}


def chunk_comparison(chunk_length: int, n: int) -> dict:
    """The chosen length with half and double. A length not shorter than the data raises (G5)."""
    if not isinstance(chunk_length, (int, np.integer)) or chunk_length < 1 or chunk_length >= n:
        raise CheckFailure("G5", "Chunk length must be at least 1 and shorter than the data.",
                           {"chunk_length": chunk_length, "n": n}, f"1 to {n - 1}")
    half = chunk_length // 2
    double = chunk_length * 2
    return {"chosen": int(chunk_length),
            "half": int(half) if half >= 1 else UNAVAILABLE,
            "double": int(double) if double < n else UNAVAILABLE,
            "n": int(n)}
