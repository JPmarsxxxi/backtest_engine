"""Stage 4d: ranking-panel generators."""
from __future__ import annotations

import numpy as np
import pytest

from mc_standard import stream
from mc_generators.base import FitRefused
from mc_generators.panels import PanelDateBlocks, PanelStockResample, PanelTwoWay

from .helpers import fit_kwargs


def _panel(rng, n=200, k=40):
    return 0.5 * rng.standard_normal(k)[None, :] + 1.0 * rng.standard_normal(n)[:, None] + rng.standard_normal((n, k))


def test_date_blocks_keep_whole_dates():
    y = _panel(np.random.default_rng(1))
    out = PanelDateBlocks(method="moving", block_length=10).fit(y, **fit_kwargs(200)).sample(stream(1, "p", 0),
                                                                                            n_steps=200)
    rows = {tuple(r) for r in y}
    assert all(tuple(r) in rows for r in out)


def test_stock_resample_keeps_columns_and_refuses_long_paths():
    y = _panel(np.random.default_rng(2))
    fitted = PanelStockResample().fit(y, **fit_kwargs(200))
    out = fitted.sample(stream(2, "p", 0), n_steps=200)
    cols = {tuple(c) for c in y.T}
    assert all(tuple(c) in cols for c in out.T)
    with pytest.raises(FitRefused):
        fitted.sample(stream(2, "p", 0), n_steps=201)


def test_two_way_reproduces_both_effect_variances():
    y = _panel(np.random.default_rng(3), 400, 400)
    fitted = PanelTwoWay().fit(y, **fit_kwargs(400))
    v = fitted.fit_record["variances"]
    assert v["date_effects"] == pytest.approx(1.0, rel=0.2) and v["stock_effects"] == pytest.approx(0.25, rel=0.25)
    out = fitted.sample(stream(3, "p", 0), n_steps=400)
    assert out.mean(axis=1).var() == pytest.approx(y.mean(axis=1).var(), rel=0.3)
    assert out.mean(axis=0).var() == pytest.approx(y.mean(axis=0).var(), rel=0.3)


def test_panels_refuse_missing_values():
    y = _panel(np.random.default_rng(4))
    y[3, 5] = np.nan
    with pytest.raises(FitRefused) as caught:
        PanelTwoWay().fit(y, **fit_kwargs(200))
    assert caught.value.code == "missing_values"
