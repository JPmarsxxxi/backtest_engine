"""Fake-data makers (D34). Every maker takes an explicit seed; the same seed gives the same panel.

Answers are the Numerai shape: five buckets 0 / .25 / .5 / .75 / 1 with shares 5 / 20 / 50 / 20 / 5 percent on every date.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..signal_hygiene import shuffle_within_dates

BUCKET_VALUES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
BUCKET_SHARES = np.array([0.05, 0.20, 0.50, 0.20, 0.05])
_CUT = np.cumsum(BUCKET_SHARES)


@dataclass
class Synthetic:
    name: str
    signal: pd.DataFrame
    answer: pd.DataFrame
    group: pd.DataFrame | None = None
    baseline: pd.DataFrame | None = None
    truth: dict = field(default_factory=dict)
    trusted: bool = True
    config: dict = field(default_factory=dict)


def bucket_rows(z: np.ndarray) -> np.ndarray:
    """Rank each row into the 5/20/50/20/5 percent buckets."""
    r = (np.argsort(np.argsort(z, axis=1), axis=1) + 0.5) / z.shape[1]
    return BUCKET_VALUES[np.minimum(np.searchsorted(_CUT, r, side="right"), 4)]


def standardise_rows(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)


def _frames(n_dates, n_stocks, start, freq):
    idx = pd.date_range(start, periods=n_dates, freq=freq)
    return idx, [f"s{i}" for i in range(n_stocks)]


def _ar1(rng, shape, rho):
    out = np.empty(shape)
    out[0] = rng.normal(size=shape[1])
    for t in range(1, shape[0]):
        out[t] = rho * out[t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=shape[1])
    return out


def flat_weights(horizon: int) -> np.ndarray:
    return np.ones(horizon)


def _check_weights(w, horizon):
    w = np.asarray(w, float)
    if w.shape != (horizon,) or not np.isfinite(w).all() or not (w != 0).any():
        raise ValueError(f"answer_weights must be {horizon} finite numbers, not all zero")
    return w


def _latent_answer(rng, n_dates, n_cols, horizon, weights):
    """Weighted sum of the next `horizon` innovations per column: neighbouring dates share horizon-1 of their pieces.

    Equal weights keep the original cumulative-sum path so the old makers' numbers are reproduced exactly."""
    w = _check_weights(weights, horizon)
    eps = rng.normal(size=(n_dates + horizon - 1, n_cols))
    if np.all(w == w[0]):
        c = np.cumsum(np.vstack([np.zeros((1, n_cols)), eps]), axis=0)
        return (c[horizon:] - c[:-horizon]) / np.sqrt(horizon)
    w = w / np.sqrt((w**2).sum())
    return sum(w[j] * eps[j:j + n_dates] for j in range(horizon))


def pure_noise(*, n_dates, n_stocks, seed, horizon, answer_weights, signal_persistence, start, freq) -> Synthetic:
    """Signal unrelated to the answer. The answer's windows overlap by `horizon` (shape set by `answer_weights`); the signal is persistent."""
    rng = np.random.default_rng(seed)
    idx, cols = _frames(n_dates, n_stocks, start, freq)
    ans = bucket_rows(_latent_answer(rng, n_dates, n_stocks, horizon, answer_weights))
    sig = _ar1(rng, (n_dates, n_stocks), signal_persistence)
    return Synthetic("pure_noise", pd.DataFrame(sig, idx, cols), pd.DataFrame(ans, idx, cols), truth=dict(ic=0.0),
                     config=dict(n_dates=n_dates, n_stocks=n_stocks, seed=seed, horizon=horizon, answer_weights=list(map(float, answer_weights)),
                                 signal_persistence=signal_persistence))


def planted_population_ic(strength: float) -> float:
    """Population rank IC of s = strength*u + sqrt(1-strength^2)*e against the bucketed answer (u = the standardised answer).

    Exact up to quadrature: corr(F_s(s), midrank(answer)) with F_s the mixture cdf of s over the five buckets.
    """
    p = BUCKET_SHARES
    v = BUCKET_VALUES
    u = (v - 0.5) / np.sqrt((p * (v - 0.5) ** 2).sum())
    mid = np.cumsum(p) - p / 2
    sd = np.sqrt(1 - strength**2)
    s = np.linspace(-9, 9, 36001)
    ds = s[1] - s[0]
    dens = np.stack([norm.pdf(s, strength * uk, sd) for uk in u])
    F = (p[:, None] * norm.cdf(s[None, :], (strength * u)[:, None], sd)).sum(0)
    e_fr = sum(p[k] * mid[k] * (F * dens[k]).sum() * ds for k in range(5))
    cov = e_fr - 0.5 * 0.5
    return float(cov / np.sqrt((1 / 12) * ((p * mid**2).sum() - 0.25)))


def planted(*, n_dates, n_stocks, seed, horizon, answer_weights, strength, signal_persistence, start, freq) -> Synthetic:
    """Known strength. `strength` is the loading on the standardised answer; truth['ic'] is the exact population rank IC."""
    base = pure_noise(n_dates=n_dates, n_stocks=n_stocks, seed=seed, horizon=horizon, answer_weights=answer_weights,
                      signal_persistence=signal_persistence, start=start, freq=freq)
    u = standardise_rows(base.answer.to_numpy())
    sig = strength * u + np.sqrt(1 - strength**2) * base.signal.to_numpy()
    return Synthetic("planted", pd.DataFrame(sig, base.signal.index, base.signal.columns), base.answer,
                     truth=dict(ic=planted_population_ic(strength), strength=strength), config=dict(base.config, strength=strength))


def leak(base: Synthetic, noise_sd: float, seed: int) -> Synthetic:
    """Signal built from the answer one date ahead (the future)."""
    rng = np.random.default_rng(seed)
    fut = base.answer.shift(-1)
    sig = standardise_rows(fut.to_numpy()) + noise_sd * rng.normal(size=fut.shape)
    return Synthetic("leak", pd.DataFrame(sig, fut.index, fut.columns), base.answer, truth=dict(leak=True), config=dict(base.config, noise_sd=noise_sd))


def leak_builder(inputs: dict) -> pd.DataFrame:
    """The leaky construction as a whole-table builder, for the truncation test."""
    return inputs["answer"].shift(-1)


def shuffled(base: Synthetic, seed: int) -> Synthetic:
    rng = np.random.default_rng(seed)
    S = shuffle_within_dates(base.signal.to_numpy(float), rng)
    return Synthetic("shuffled", pd.DataFrame(S, base.signal.index, base.signal.columns), base.answer, truth=dict(ic=0.0), config=base.config)


def baseline_duplicate(*, n_dates, n_stocks, seed, horizon, answer_weights, strength, copy_noise, start, freq) -> Synthetic:
    """A baseline with real strength and a signal that is that baseline plus `copy_noise` of independent noise: adds nothing beyond it."""
    pl = planted(n_dates=n_dates, n_stocks=n_stocks, seed=seed, horizon=horizon, answer_weights=answer_weights, strength=strength,
                 signal_persistence=0.0, start=start, freq=freq)
    rng = np.random.default_rng(seed + 1)
    sig = pl.signal.to_numpy() + copy_noise * rng.normal(size=pl.signal.shape)
    return Synthetic("baseline_duplicate", pd.DataFrame(sig, pl.signal.index, pl.signal.columns), pl.answer, baseline=pl.signal, truth=dict(extra=0.0),
                     config=dict(pl.config, copy_noise=copy_noise))


def group_factor(*, n_dates, n_stocks, n_groups, seed, group_loading, horizon, answer_weights, start, freq) -> Synthetic:
    """A group (country) effect shared by the answer and the signal, plus noise on both. The signal has no stock-level skill.

    The group effect moves through time with the same window as the stock part (D59), so the answer keeps the real overlap shape."""
    rng = np.random.default_rng(seed)
    idx, cols = _frames(n_dates, n_stocks, start, freq)
    g = rng.integers(0, n_groups, n_stocks)
    eff = _latent_answer(rng, n_dates, n_groups, horizon, answer_weights)[:, g]
    z = group_loading * eff + _latent_answer(rng, n_dates, n_stocks, horizon, answer_weights)
    sig = eff + 0.5 * rng.normal(size=eff.shape)
    lab = np.tile(np.array([f"g{k}" for k in g]), (n_dates, 1))
    return Synthetic("group_factor", pd.DataFrame(sig, idx, cols), pd.DataFrame(bucket_rows(z), idx, cols), group=pd.DataFrame(lab, idx, cols),
                     truth=dict(raw_positive=True, neutral_ic=0.0),
                     config=dict(n_groups=n_groups, group_loading=group_loading, seed=seed, answer_weights=list(map(float, answer_weights))))


def block_resampled(base: Synthetic, block: int, horizon: int, seed: int) -> Synthetic:
    """Answers resampled by whole date-blocks (>= one horizon, so the overlap inside a block is kept); the signal stays put."""
    if block < horizon:
        raise ValueError("block must be at least one horizon long")
    rng = np.random.default_rng(seed)
    n = len(base.answer)
    starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    pick = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    ans = pd.DataFrame(base.answer.to_numpy()[pick], base.answer.index, base.answer.columns)
    return Synthetic("block_resampled", base.signal, ans, group=base.group, truth=dict(ic=0.0), config=dict(block=block, seed=seed))


def window_replay(signal: pd.DataFrame, answer: pd.DataFrame, length: int, seed: int) -> Synthetic:
    """A random window of the real signal and answer (the caller passes non-sealed dates only). A sanity baseline, not a null."""
    rng = np.random.default_rng(seed)
    s = int(rng.integers(0, len(answer) - length + 1))
    return Synthetic("window_replay", signal.iloc[s:s + length], answer.iloc[s:s + length], truth={}, config=dict(start=s, length=length, seed=seed))


def shock_dates(base: Synthetic, start: int, length: int, mode: str, seed: int) -> Synthetic:
    """Cut the signal's strength to 0 (fresh noise) or flip it for `length` dates from position `start`."""
    rng = np.random.default_rng(seed)
    S = base.signal.to_numpy().copy()
    sl = slice(start, start + length)
    if mode == "zero":
        S[sl] = rng.normal(size=S[sl].shape)
    elif mode == "flip":
        S[sl] = -S[sl]
    else:
        raise ValueError("mode must be 'zero' or 'flip'")
    return Synthetic(f"{base.name}+shock_{mode}", pd.DataFrame(S, base.signal.index, base.signal.columns), base.answer, group=base.group,
                     baseline=base.baseline, truth=dict(base.truth, shock=(start, length, mode)), config=dict(base.config))
