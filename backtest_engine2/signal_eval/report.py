"""Labelled plots (D23, D44). Every plot: plain-word axis labels with units, a finding-style title, a legend, one reading sentence."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics as M
from ._rank import avg_rank
from .engine import ScoreResult

BLUE, ORANGE, GREY = "#2a6fb0", "#c8641e", "#6b6b6b"


def _finish(fig, ax, title, xlabel, ylabel, reading):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, f"How to read: {reading}   [{M.NO_PRICES_LINE}]", fontsize=7, color=GREY, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def cumulative_score(res: ScoreResult, name: str):
    """Running sum of the per-date score: a steady climb means a steady edge; flat or falling stretches are where it stopped working."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ic = res.per_date["ic"]
    ax.plot(ic.index, ic.fillna(0).cumsum(), color=BLUE, lw=2, label=f"{name}: running sum of weekly score")
    ax.axhline(0, color=GREY, lw=1, label="no skill (zero)")
    end = ic.fillna(0).sum()
    title = f"{name} {'builds' if end > 0 else 'does not build'} score over time (total {end:+.2f})"
    return _finish(fig, ax, title, "Date", "Running sum of rank correlation (unitless)",
                   "each step is one date's rank correlation between the signal and the answer; the line rises when the signal ranked stocks well.")


def block_means(res: ScoreResult, name: str):
    """Mean score and extra score per block with a 95 percent band from the overlap-adjusted error."""
    t = res.block_table()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(t))
    for off, key, col, lab in ((-0.12, "mean_score", BLUE, "mean score"), (0.12, "extra_mean", ORANGE, "extra score over baseline")):
        se = t["se" if key == "mean_score" else "extra_se"].astype(float)
        ax.errorbar(x + off, t[key].astype(float), yerr=1.96 * se, fmt="o", color=col, capsize=3, label=lab)
    ax.axhline(0, color=GREY, lw=1, label="zero")
    ax.set_xticks(x, [f"{b}\n(eff. n {t.loc[b, 'n_eff']:.0f})" for b in t.index])
    return _finish(fig, ax, f"{name}: score by block, with how many independent looks stand behind each", "Block (effective sample in brackets)",
                   "Rank correlation (unitless)", "dots are block means, bars are 95 percent bands using the effective sample; a bar crossing zero means that block cannot tell it from luck.")


def rank_autocorr_curve(res: ScoreResult, name: str, max_lag: int):
    """How fast the ranking changes: rank correlation of today's scores with the scores k dates ago."""
    S = res.scores
    R = avg_rank(S.to_numpy(float))
    vals = []
    for k in range(1, max_lag + 1):
        a, b = R[k:], R[:-k]
        m = ~np.isnan(a) & ~np.isnan(b)
        from ._rank import row_corr
        vals.append(np.nanmean(row_corr(a, b, m)))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, max_lag + 1), vals, "o-", color=BLUE, label=f"{name}: rank correlation with k dates ago")
    ax.axhline(0, color=GREY, lw=1, label="no memory (zero)")
    half = next((k for k, v in enumerate(vals, 1) if v < 0.5), None)
    title = f"{name}'s ranking {'stays about half-intact for ' + str(half - 1) + ' dates' if half else 'stays mostly intact over the whole range'}"
    return _finish(fig, ax, title, "Dates apart (grid steps)", "Rank correlation of scores (unitless)",
                   "1.0 means stocks keep the same order; the faster it falls, the faster the signal changes and the more it would trade.")
