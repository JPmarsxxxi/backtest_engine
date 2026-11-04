"""Generator validator gate (D36). Thresholds are required and come from the SPEC; a failing generator's output is marked untrusted."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._rank import avg_rank, row_corr
from .makers import BUCKET_VALUES, Synthetic


@dataclass(frozen=True)
class ValidatorSpec:
    share_tol: float      # max absolute gap between a fake date's bucket share and the real mean share
    overlap_tol: float    # max absolute gap in answer rank correlation between dates k apart (k = 1..overlap_lags)
    overlap_lags: int
    stocks_tol: float     # max relative gap in median scored stocks per date
    group_tol: float      # max absolute gap in sorted group shares


def _bucket_shares(a: pd.DataFrame) -> np.ndarray:
    v = a.to_numpy()
    return np.stack([(np.isclose(v, b) & ~np.isnan(v)).sum(1) / np.maximum((~np.isnan(v)).sum(1), 1) for b in BUCKET_VALUES], axis=1)


def _overlap(a: pd.DataFrame, lags: int) -> np.ndarray:
    R = avg_rank(a.to_numpy())
    out = []
    for k in range(1, lags + 1):
        M = ~np.isnan(R[k:]) & ~np.isnan(R[:-k])
        out.append(np.nanmean(row_corr(R[k:], R[:-k], M)))
    return np.array(out)


def validate(syn: Synthetic, real_answer: pd.DataFrame, spec: ValidatorSpec, real_group: pd.DataFrame | None = None) -> dict:
    checks = {}
    real_share = _bucket_shares(real_answer).mean(0)
    checks["bucket_shares"] = float(np.abs(_bucket_shares(syn.answer) - real_share).max())
    checks["overlap_pattern"] = float(np.abs(_overlap(syn.answer, spec.overlap_lags) - _overlap(real_answer, spec.overlap_lags)).max())
    mr, ms = np.median((~real_answer.isna()).sum(1)), np.median((~syn.answer.isna()).sum(1))
    checks["stocks_per_date"] = float(abs(ms - mr) / mr)
    if real_group is not None:
        if syn.group is None:
            checks["group_mix"] = float("inf")
        else:
            a = np.sort(real_group.iloc[0].value_counts(normalize=True).to_numpy())[::-1]
            b = np.sort(syn.group.iloc[0].value_counts(normalize=True).to_numpy())[::-1]
            n = max(len(a), len(b))
            checks["group_mix"] = float(np.abs(np.pad(a, (0, n - len(a))) - np.pad(b, (0, n - len(b)))).max())
    limits = dict(bucket_shares=spec.share_tol, overlap_pattern=spec.overlap_tol, stocks_per_date=spec.stocks_tol, group_mix=spec.group_tol)
    passed = {k: v <= limits[k] for k, v in checks.items()}
    ok = all(passed.values())
    syn.trusted = ok
    return dict(gaps=checks, limits={k: limits[k] for k in checks}, passed=passed, trusted=ok)
