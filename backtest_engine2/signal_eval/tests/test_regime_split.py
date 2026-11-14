"""RegimeBalancedSplit (trading-data decisions 12/17, criterion T17)."""
import json

import numpy as np
import pandas as pd
import pytest

from signal_eval.guard import Guard
from signal_eval.splitters import RegimeBalancedSplit, SplitError, derived_purge

from .helpers import make_panel


@pytest.fixture
def vault_guard(tmp_path):
    doc = {"slices": [
        {"name": "TRAIN_1", "from": "2010-01-01", "to_exclusive": "2012-03-01", "sealed": False},
        {"name": "VAULT_state_1", "from": "2012-03-01", "to_exclusive": "2012-06-01", "sealed": True},
        {"name": "TRAIN_2", "from": "2012-06-01", "to_exclusive": "2014-01-01", "sealed": False},
        {"name": "TEST", "from": "2014-01-01", "to_exclusive": "2015-01-01", "sealed": True},
    ]}
    p = tmp_path / "splits.json"
    p.write_text(json.dumps(doc))
    return Guard(p)


def quarter_labels(dates, rare=None):
    """state_0 / state_1 alternating by calendar quarter; `rare` = keep state_1 only in that many quarters."""
    q = dates.to_period("Q")
    uq = list(pd.unique(q))
    lab = pd.Series(["state_0" if uq.index(x) % 2 == 0 else "state_1" for x in q], index=dates)
    if rare is not None:
        ones = [p for i, p in enumerate(uq) if i % 2 == 1][rare:]
        lab[q.isin(ones)] = "state_0"
    return lab


def panel(guard, n_stocks=30):
    return make_panel(guard, n_stocks=n_stocks, names=("TRAIN_1", "TRAIN_2"))[0]


def test_folds_balanced_separated_and_never_sealed(vault_guard):
    p = panel(vault_guard)
    lab = quarter_labels(p.dates)
    rb = RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1", "TRAIN_2"], purge=derived_purge(p), embargo=2, k=5)
    overall = lab.value_counts(normalize=True)
    assert len(rb.folds) == 5
    gp = p._gpos
    sealed = [vault_guard.by_name[n] for n in vault_guard.sealed_names()]
    for f in rb.folds:
        sh = lab[f.test].value_counts(normalize=True).reindex(overall.index, fill_value=0)
        assert (sh - overall).abs().max() <= 0.10
        assert len(f.train) and not set(f.train) & set(f.test)
        tpos, trpos = gp[f.test].to_numpy(), gp[f.train].to_numpy()
        assert np.abs(trpos[:, None] - tpos[None, :]).min() > derived_purge(p) + 2
        for s in sealed:
            assert not ((f.test >= s.lo) & (f.test < s.hi)).any() and not ((f.train >= s.lo) & (f.train < s.hi)).any()
    assert sorted(np.concatenate([f.test.values for f in rb.folds])) == sorted(p.dates.values)
    assert rb.identity_sha() != RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1", "TRAIN_2"], purge=derived_purge(p),
                                                    embargo=3, k=5).identity_sha()


def test_purge_below_derived_minimum_raises(vault_guard):
    p = panel(vault_guard)
    with pytest.raises(SplitError, match="derived minimum"):
        RegimeBalancedSplit(p, labels=quarter_labels(p.dates), pool_blocks=["TRAIN_1"], purge=derived_purge(p) - 1, embargo=0)


def test_sealed_pool_block_refused(vault_guard):
    p = panel(vault_guard)
    with pytest.raises(SplitError, match="sealed"):
        RegimeBalancedSplit(p, labels=quarter_labels(p.dates), pool_blocks=["TRAIN_1", "VAULT_state_1"], purge=5, embargo=0)


def test_impossible_balance_names_the_regime(vault_guard):
    p = panel(vault_guard)
    with pytest.raises(SplitError, match=r"cannot balance regime state_1: \d+ block\(s\) tagged state_1 for 5 folds"):
        RegimeBalancedSplit(p, labels=quarter_labels(p.dates, rare=1), pool_blocks=["TRAIN_1", "TRAIN_2"], purge=5, embargo=0,
                            tolerance=0.03)


def test_too_few_blocks_and_bad_args(vault_guard):
    p = panel(vault_guard)
    lab = quarter_labels(p.dates)
    with pytest.raises(SplitError, match="has no block"):
        RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1"], purge=5, embargo=0, k=40)
    with pytest.raises(SplitError, match="k >= 2"):
        RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1"], purge=5, embargo=0, k=1)
    with pytest.raises(SplitError, match="tolerance"):
        RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1"], purge=5, embargo=0, tolerance=1.5)
    with pytest.raises(SplitError, match="no regime label"):
        RegimeBalancedSplit(p, labels=lab.iloc[3:], pool_blocks=["TRAIN_1"], purge=5, embargo=0)
    with pytest.raises(SplitError, match="mode"):
        RegimeBalancedSplit(p, labels=lab, pool_blocks=["TRAIN_1"], purge=5, embargo=0, mode="sector")
    with pytest.raises(SplitError, match="market mode needs"):
        RegimeBalancedSplit(p, labels=lab.to_frame(), pool_blocks=["TRAIN_1"], purge=5, embargo=0)


def test_instrument_mode_single_ok_multi_raises(vault_guard):
    one = panel(vault_guard, n_stocks=1)
    lab = quarter_labels(one.dates).to_frame(one.assets[0])
    rb = RegimeBalancedSplit(one, labels=lab, pool_blocks=["TRAIN_1", "TRAIN_2"], purge=5, embargo=0, mode="instrument")
    assert len(rb.folds) == 5
    many = panel(vault_guard)
    with pytest.raises(SplitError, match="multi-symbol panel"):
        RegimeBalancedSplit(many, labels=pd.DataFrame({a: quarter_labels(many.dates) for a in many.assets}),
                            pool_blocks=["TRAIN_1"], purge=5, embargo=0, mode="instrument")
    with pytest.raises(SplitError, match="DataFrame"):
        RegimeBalancedSplit(one, labels=quarter_labels(one.dates), pool_blocks=["TRAIN_1"], purge=5, embargo=0, mode="instrument")
