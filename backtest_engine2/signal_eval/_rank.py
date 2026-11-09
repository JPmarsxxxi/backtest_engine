"""Per-date rank kernel shared by hygiene, the engine and the simulators. Plain numpy, date x asset arrays."""
from __future__ import annotations

import numpy as np
import pandas as pd


def avg_rank(X: np.ndarray) -> np.ndarray:
    """Average ranks along each row (1-based); NaN stays NaN. Ties share the mean of the ranks they span."""
    return pd.DataFrame(X).rank(axis=1, method="average").to_numpy(dtype=np.float64)


def row_corr(X: np.ndarray, Y: np.ndarray, M: np.ndarray, min_n: int = 3) -> np.ndarray:
    """Pearson of X and Y along each row over the cells where M is True. NaN when fewer than min_n cells or a side is constant."""
    n = M.sum(1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        Xm = np.where(M, X, 0.0)
        Ym = np.where(M, Y, 0.0)
        xc = np.where(M, X - Xm.sum(1, keepdims=True) / n[:, None], 0.0)
        yc = np.where(M, Y - Ym.sum(1, keepdims=True) / n[:, None], 0.0)
        sxx = (xc * xc).sum(1)
        syy = (yc * yc).sum(1)
        sxy = (xc * yc).sum(1)
        out = sxy / np.sqrt(sxx * syy)
    bad = (n < min_n) | (sxx <= 1e-12 * np.maximum(n, 1)) | (syy <= 1e-12 * np.maximum(n, 1))
    out[bad] = np.nan
    return out


def row_partial(X: np.ndarray, Y: np.ndarray, B: np.ndarray, M: np.ndarray, min_n: int = 3) -> np.ndarray:
    """Partial correlation of X and Y given B along each row, over cells where M is True."""
    rxy = row_corr(X, Y, M, min_n)
    rxb = row_corr(X, B, M, min_n)
    ryb = row_corr(Y, B, M, min_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (rxy - rxb * ryb) / np.sqrt((1 - rxb**2) * (1 - ryb**2))
    out[(np.abs(rxb) > 1 - 1e-9) | (np.abs(ryb) > 1 - 1e-9)] = np.nan
    return out


def row_partial_pwl(X: np.ndarray, Y: np.ndarray, B: np.ndarray, M: np.ndarray, pieces: int, min_n: int = 3) -> np.ndarray:
    """Correlation of X and Y along each row after removing from both a piecewise-linear function of B's rank (D60).

    B is rescaled per row to 0-1 over the cells in M; hinges sit at the interior multiples of 1/pieces."""
    out = np.full(X.shape[0], np.nan)
    knots = np.arange(1, pieces) / pieces
    for i in range(X.shape[0]):
        m = M[i]
        n = int(m.sum())
        if n < max(min_n, pieces + 2):
            continue
        b = B[i][m]
        lo, hi = b.min(), b.max()
        if hi - lo <= 0:
            continue
        b = (b - lo) / (hi - lo)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(n), b] + [np.maximum(b - k, 0.0) for k in knots]))
        x, y = X[i][m], Y[i][m]
        x = x - Q @ (Q.T @ x)
        y = y - Q @ (Q.T @ y)
        sxx, syy = x @ x, y @ y
        if sxx <= 1e-12 * n or syy <= 1e-12 * n:
            continue
        out[i] = (x @ y) / np.sqrt(sxx * syy)
    return out


def row_demean_groups(X: np.ndarray, G: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Subtract the within-group mean (per row, over cells where M is True). G holds integer codes, -1 for no label."""
    out = np.full(X.shape, np.nan)
    for i in range(X.shape[0]):
        m = M[i] & (G[i] >= 0)
        if not m.any():
            continue
        g = G[i][m]
        v = X[i][m]
        k = int(g.max()) + 1
        s = np.bincount(g, weights=v, minlength=k)
        c = np.bincount(g, minlength=k)
        out[i, m] = v - (s / np.maximum(c, 1))[g]
    return out
