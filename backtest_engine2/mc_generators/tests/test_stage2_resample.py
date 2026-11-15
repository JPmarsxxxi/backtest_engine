"""Stage 2: resamplers' own behaviour and refusals."""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import CheckFailure, stream
from mc_generators.base import FitRefused
from mc_generators.resample import BlockBootstrap, IidResample, Permutation, block_indices

from .helpers import fit_kwargs


def _data(n=200, assets=3):
    return np.arange(n * assets, dtype=float).reshape(n, assets)


def test_iid_rows_are_whole_observed_rows():
    data = _data()
    out = IidResample().fit(data, **fit_kwargs(200)).sample(stream(1, "a", 0), n_steps=500)
    rows = {tuple(r) for r in data}
    assert all(tuple(r) in rows for r in out)


def test_permutation_keeps_exact_values_and_refuses_long_paths():
    data = _data()
    fitted = Permutation().fit(data, **fit_kwargs(200))
    out = fitted.sample(stream(1, "a", 0), n_steps=200)
    assert sorted(map(tuple, out)) == sorted(map(tuple, data)) and not np.array_equal(out, data)
    with pytest.raises(FitRefused) as caught:
        fitted.sample(stream(1, "a", 0), n_steps=201)
    assert caught.value.code == "path_too_long"


def test_block_length_must_be_stated_and_possible():
    with pytest.raises(CheckFailure) as caught:
        BlockBootstrap(method="moving", block_length=None)
    assert caught.value.rule_id == "Q7"
    with pytest.raises(CheckFailure) as caught:
        BlockBootstrap(method="moving", block_length=200).fit(_data(), **fit_kwargs(200))
    assert caught.value.rule_id == "G5"
    with pytest.raises(FitRefused):
        BlockBootstrap(method="sideways", block_length=5)


@pytest.mark.parametrize("method", ["stationary", "circular", "moving"])
def test_blocks_are_runs_of_consecutive_rows(method):
    rng = stream(2, "b", 0)
    rows = block_indices(rng, 100, 1000, method, 10)
    steps = np.diff(rows)
    consecutive = np.isin(steps, (1, -99))  # -99 is a circular wrap from row 99 to row 0.
    if method == "moving":
        consecutive = steps == 1
    breaks = np.sum(~consecutive)
    assert 1000 / 10 * 0.6 < breaks + 1 < 1000 / 10 * 1.6  # About one block start per 10 rows.
    if method == "moving":
        assert rows.max() <= 99


def test_block_fit_record_reports_half_double_and_suggestion():
    data = np.random.default_rng(0).standard_normal((400, 2))
    record = BlockBootstrap(method="stationary", block_length=12).fit(data, **fit_kwargs(400)).fit_record
    assert record["block_length"]["half"] == 6 and record["block_length"]["double"] == 24
    assert "politis_white_stationary" in record
