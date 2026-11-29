import os

import numpy as np
import pandas as pd
import pytest

from signal_eval import metrics as M
from signal_eval import selection as sel
from signal_eval.registry import Registry, RegistryError, trial_key
from signal_eval.simulation import makers as mk
from signal_eval.simulation.power import quick_series

T, N, H, LAG, R = 300, 150, 12, 12, 2000
_NULL = {}


def null_series():
    """2000 random null signals (fresh each date) against answers that overlap by the horizon. Computed once."""
    if "x" not in _NULL:
        ser = np.empty((R, T))
        for i in range(R):
            s = mk.pure_noise(n_dates=T, n_stocks=N, seed=9000 + i, horizon=H, answer_weights=mk.flat_weights(H), signal_persistence=0.0, start="2010-01-01", freq="W-FRI")
            ser[i] = quick_series(s)
        _NULL["x"] = ser
    return _NULL["x"]


def _cards(ser):
    return [M.pooled_nw(ser[i], np.arange(T), LAG, 1) for i in range(len(ser))]


# ------------------------------------------------------------------ B. deflated score proof
def test_B1_null_signals_flagged_real_at_95_percent_about_5_percent():
    c = _cards(null_series())
    rate = np.mean([sel.deflated_score(x["mean"], x["se"], 1) > 0.95 for x in c])
    assert abs(rate - 0.05) <= 0.01, rate


def test_B2_at_K1_deflated_equals_probability_above_zero_to_1e9():
    for mean, se in [(0.01, 0.004), (-0.003, 0.002), (0.0, 0.01), (0.05, 0.03)]:
        assert abs(sel.deflated_score(mean, se, 1) - M.prob_above(mean, se, 0.0)) < 1e-9
    assert abs(sel.deflated_score(0.01, 0.004, 0) - M.prob_above(0.01, 0.004, 0.0)) < 1e-9  # K below 1 is floored at 1


def test_B3_luck_rises_and_deflated_score_falls_with_K():
    ks = [1, 2, 5, 20, 100, 1000]
    luck = [sel.luck_level(k, 0.004) for k in ks]
    dsc = [sel.deflated_score(0.012, 0.004, k) for k in ks]
    assert luck[0] == 0.0 and all(b > a for a, b in zip(luck, luck[1:]))
    assert all(b < a for a, b in zip(dsc, dsc[1:]))


def test_B4_block_signflip_agrees_with_closed_form():
    ser = null_series()
    c = _cards(ser)
    closed = np.mean([sel.deflated_score(x["mean"], x["se"], 1) > 0.95 for x in c])
    flip = np.mean([sel.signflip_pvalue(ser[i], block=H, reps=499, seed=i) < 0.05 for i in range(R)])
    assert abs(closed - 0.05) <= 0.01 and abs(flip - 0.05) <= 0.01 and abs(closed - flip) <= 0.02, (closed, flip)


def test_B4_signflip_max_null_matches_the_luck_level_for_many_trials():
    ser = null_series()[:50]  # K = 50 unrelated trials
    mean_se = np.mean([x["se"] for x in _cards(ser)])
    mx = sel.signflip_max_null(ser.T, block=H, reps=400, seed=1)
    closed = sel.luck_level(50, mean_se)
    assert mx.mean() == pytest.approx(closed, rel=0.15)


def test_effective_k_merges_correlated_trials_and_sanity_corrections():
    ser = null_series()[:6].T
    base = ser[:, 0]
    df = pd.DataFrame({"a": base, "b": base + 0.01 * ser[:, 1], "c": ser[:, 2], "d": ser[:, 3]})
    assert sel.k_effective(df, threshold=0.7) == 3
    d = sel.sanity_corrections(0.01, 10)
    assert d["sidak"] == pytest.approx(1 - 0.99**10) and d["bonferroni"] == pytest.approx(0.1)


# ------------------------------------------------------------------ G. registry
def _log(reg, i=0, spec="a" * 64, splitter="s1", data="d1", family="fam", committed=False, rule=None, mean=0.01, cfg=None):
    idx = pd.date_range("2010-01-01", periods=30, freq="W-FRI")
    s = pd.Series(np.random.default_rng(i).normal(size=30) * 0.02 + mean, idx)
    card = dict(mean_score=mean, se=0.004, t=mean / 0.004, n_eff=20.0, n_dates=30, extra_mean=0.001)
    return reg.log(spec_sha256=spec, engine_config=cfg or {"nw": 12}, splitter_sha=splitter, splits_sha256="x" * 64, data_sha=data, ic_series=s,
                   card=card, tripwire_flagged=False, guard_log_hash="g", family=family, committed=committed, rule_file=rule)


def test_G_same_spec_same_data_is_one_trial_and_any_change_is_new(tmp_path):
    reg = Registry(tmp_path)
    a = _log(reg)
    assert _log(reg) == a and len(reg.list()) == 1
    ids = {a, _log(reg, spec="b" * 64), _log(reg, data="d2"), _log(reg, splitter="s2"), _log(reg, cfg={"nw": 24})}
    assert len(ids) == 5 and len(reg.list()) == 5
    with pytest.raises(RegistryError, match="different mean"):
        _log(reg, mean=0.02)  # same key, different result: not deterministic


def test_G_exploratory_counts_toward_k_and_is_shown_separately(tmp_path):
    rule = tmp_path / "rule.md"
    rule.write_text("supported if t >= 1.96")
    reg = Registry(tmp_path / "r")
    _log(reg, spec="1" * 64, committed=True, rule=str(rule))
    _log(reg, spec="2" * 64)
    _log(reg, spec="3" * 64)
    assert reg.k() == dict(committed=1, exploratory=2, total=3)
    with pytest.raises(RegistryError, match="rule file"):
        _log(reg, spec="4" * 64, committed=True)
    r = reg.get(_log(reg, spec="1" * 64, committed=True, rule=str(rule)))
    assert len(r["rule_sha256"]) == 64


def test_G_deflated_for_floors_K_at_1_and_flags_mixed_splitters(tmp_path):
    reg = Registry(tmp_path)
    t = _log(reg)
    d = reg.deflated_for(t, k_mode="count")
    assert d["K"] == 1 and d["luck_level"] == 0.0 and d["deflated_score"] == pytest.approx(M.prob_above(0.01, 0.004, 0.0), abs=1e-9)
    _log(reg, spec="b" * 64, splitter="other")
    d2 = reg.deflated_for(t, k_mode="count")
    assert d2["K"] == 2 and d2["mixes_splitters"] and d2["deflated_score"] < d["deflated_score"]
    with pytest.raises(RegistryError):
        reg.deflated_for(t, k_mode="effective")
    assert reg.deflated_for(t, k_mode="effective", threshold=0.5)["K"] >= 1
    with pytest.raises(RegistryError):
        reg.deflated_for(t, k_mode="bogus")


def test_G_no_delete_nan_refused_atomic_files(tmp_path):
    reg = Registry(tmp_path)
    assert not any(hasattr(reg, n) for n in ("delete", "remove", "drop", "clear"))
    idx = pd.date_range("2010-01-01", periods=5, freq="W-FRI")
    with pytest.raises(RegistryError, match="NaN"):
        reg.log(spec_sha256="a" * 64, engine_config={}, splitter_sha="s", splits_sha256="x", data_sha="d", ic_series=pd.Series(np.nan, idx),
                card=dict(mean_score=np.nan, se=1, t=1, n_eff=1), tripwire_flagged=False, guard_log_hash="g", family="f", committed=False)
    _log(reg)
    assert not [f for f in os.listdir(tmp_path / "trials") if f.endswith(".tmp")]
    assert trial_key("a", {"x": 1}, "s", "p", "d") == trial_key("a", {"x": 1}, "s", "p", "d")
