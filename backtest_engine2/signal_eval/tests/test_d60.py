"""D60: the extra score removes a piecewise-linear function of the baseline's rank, so a noisy copy of the baseline adds about 0."""
import numpy as np
from scipy.stats import norm

from signal_eval._rank import avg_rank, row_partial, row_partial_pwl
from signal_eval.engine import EXTRA_PIECES

CUTS = norm.ppf(np.cumsum([0.05, 0.2, 0.5, 0.2]))


def _world(seed, n_dates=200, n_stocks=3000, own=0.0, copy=True):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n_dates, n_stocks))
    S = rng.normal(size=B.shape)
    X = B + 0.3 * rng.normal(size=B.shape) if copy else S
    A = np.digitize(0.3 * B + own * S + rng.normal(size=B.shape), CUTS).astype(float)
    return avg_rank(X), avg_rank(A), avg_rank(B), np.ones(B.shape, bool)


def test_pieces_fixed_at_ten():
    assert EXTRA_PIECES == 10


def test_noisy_copy_of_baseline_scores_about_zero_extra():
    X, A, B, M = _world(7)
    old, new = row_partial(X, A, B, M), row_partial_pwl(X, A, B, M, EXTRA_PIECES)
    se = new.std() / np.sqrt(len(new))
    assert abs(new.mean()) < 3 * se
    assert old.mean() > 3 * old.std() / np.sqrt(len(old))


def test_independent_signal_and_real_skill_unchanged():
    for own in (0.0, 0.2):
        X, A, B, M = _world(11, n_dates=60, own=own, copy=False)
        old, new = row_partial(X, A, B, M), row_partial_pwl(X, A, B, M, EXTRA_PIECES)
        assert np.abs(new - old).max() < 0.01


def test_missing_cells_and_short_rows_give_nan():
    X, A, B, M = _world(3, n_dates=3, n_stocks=50)
    M[1, 8:] = False
    M[2, :] = False
    out = row_partial_pwl(X, A, B, M, EXTRA_PIECES)
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
