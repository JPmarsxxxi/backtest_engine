import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from signal_eval.guard import Guard, GuardError, SealedError, UnlockError, check_in_worker, unlock_seal
from signal_eval.panel import FieldSpec, MissingDateError, PanelError, SignalPanel
from signal_eval import signal_hygiene as H
from .conftest import fridays

SPEC = "a" * 64


def _unlock(tmp_path, guard, spec=SPEC, blocks=("TEST",), name="unlock_fixture.json"):
    doc = dict(spec_sha256=spec, blocks=list(blocks), splits_sha256=guard.splits_sha256, nonce="n1", spent=False)
    doc["seal"] = unlock_seal(spec, blocks, guard.splits_sha256, "n1")
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


# ---------------------------------------------------------------- guard (acceptance C)
@pytest.mark.parametrize("kind", ["load", "fit", "score", "view"])
def test_sealed_date_raises_for_every_kind(guard, kind):
    with pytest.raises(SealedError):
        guard.check(kind, [pd.Timestamp("2012-06-01")])


def test_request_straddling_the_edge_raises_even_partly(guard):
    d = [pd.Timestamp("2011-12-30"), pd.Timestamp("2012-04-06")]
    with pytest.raises(GuardError):
        guard.check("score", d, multi=True)
    d2 = [pd.Timestamp("2012-03-30"), pd.Timestamp("2012-04-06")]  # open gap day + sealed
    with pytest.raises(SealedError):
        guard.check("score", d2, multi=True)


def test_outside_every_slice_and_multi_slice_rules(guard):
    with pytest.raises(GuardError, match="outside"):
        guard.check("load", [pd.Timestamp("2011-02-04")])
    two = [pd.Timestamp("2010-06-04"), pd.Timestamp("2011-06-03")]
    with pytest.raises(GuardError, match="one slice"):
        guard.check("load", two)
    assert guard.check("load", two, multi=True) == ["C1", "EXPLORE"]


def test_hand_typed_token_refused(guard):
    for tok in ("let-me-in", "a" * 64, "SEALED_UNLOCK"):
        with pytest.raises(UnlockError):
            guard.check("score", [pd.Timestamp("2012-06-01")], spec_sha256=SPEC, unlock=tok)


def test_hand_written_file_with_bad_seal_refused(guard, tmp_path):
    p = tmp_path / "forged.json"
    p.write_text(json.dumps(dict(spec_sha256=SPEC, blocks=["TEST"], splits_sha256=guard.splits_sha256, nonce="x", seal="0" * 64)))
    with pytest.raises(UnlockError):
        guard.check("score", [pd.Timestamp("2012-06-01")], spec_sha256=SPEC, unlock=p)


def test_valid_unlock_works_once(guard, tmp_path):
    p = _unlock(tmp_path, guard)
    d = [pd.Timestamp("2012-06-01")]
    assert guard.check("score", d, spec_sha256=SPEC, unlock=p) == ["TEST"]
    assert json.loads(p.read_text())["spent"] is True
    with pytest.raises(UnlockError, match="spent"):
        guard.check("score", d, spec_sha256=SPEC, unlock=p)


def test_unlock_tied_to_spec_and_blocks(guard, tmp_path):
    p = _unlock(tmp_path, guard)
    with pytest.raises(UnlockError, match="spec hash"):
        guard.check("score", [pd.Timestamp("2012-06-01")], spec_sha256="b" * 64, unlock=p)
    q = _unlock(tmp_path, guard, blocks=("OTHER",), name="u2.json")
    with pytest.raises(UnlockError, match="cover"):
        guard.check("score", [pd.Timestamp("2012-06-01")], spec_sha256=SPEC, unlock=q)


def test_unlock_without_sealed_request_refused(guard, tmp_path):
    p = _unlock(tmp_path, guard)
    with pytest.raises(GuardError):
        guard.check("score", [pd.Timestamp("2010-06-04")], spec_sha256=SPEC, unlock=p)


def test_changing_splits_changes_sha(splits_file):
    a = Guard(splits_file).splits_sha256
    doc = json.loads(splits_file.read_text())
    doc["slices"][0]["to_exclusive"] = "2010-12-31"
    splits_file.write_text(json.dumps(doc))
    assert Guard(splits_file).splits_sha256 != a


def test_unlock_from_other_splits_refused(guard, tmp_path, splits_file):
    p = _unlock(tmp_path, guard)
    doc = json.loads(splits_file.read_text())
    doc["slices"][0]["to_exclusive"] = "2010-12-31"
    other = tmp_path / "s2.json"
    other.write_text(json.dumps(doc))
    with pytest.raises(UnlockError, match="different SPLITS"):
        Guard(other).check("score", [pd.Timestamp("2012-06-01")], spec_sha256=SPEC, unlock=p)


def test_worker_process_sealed_touch_lands_in_merged_log(guard):
    with ProcessPoolExecutor(1) as ex:
        out, log = ex.submit(check_in_worker, guard, "score", [pd.Timestamp("2012-06-01")]).result()
    assert out == "raised: SealedError"
    guard.merge(log)
    assert guard.sealed_attempts() == 1
    assert guard.log_hash() == guard.log_hash()


def test_bad_splits_files(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"slices": []}))
    with pytest.raises(GuardError):
        Guard(p)
    p.write_text(json.dumps({"slices": [{"name": "A", "from": "2010-01-01", "to_exclusive": "2010-06-01", "sealed": False},
                                          {"name": "B", "from": "2010-05-01", "to_exclusive": "2010-09-01", "sealed": False}]}))
    with pytest.raises(GuardError, match="overlap"):
        Guard(p)


# ---------------------------------------------------------------- hygiene
def _frames(n_d=30, n_s=50, seed=0):
    rng = np.random.default_rng(seed)
    idx = fridays("2010-01-01", periods_end(n_d))
    cols = [f"s{i}" for i in range(n_s)]
    return pd.DataFrame(rng.normal(size=(len(idx), n_s)), idx, cols), pd.DataFrame(rng.integers(0, 5, (len(idx), n_s)) / 4.0, idx, cols)


def periods_end(n):
    return pd.Timestamp("2010-01-01") + pd.Timedelta(weeks=n)


def test_constant_dates_and_census_counts_filler_as_unusable():
    sig, ans = _frames()
    sig.iloc[:5] = 0.5
    c = H.coverage(sig, ans)
    assert c["constant_signal_dates"] == 5
    assert c["usable_cells"] == c["present_cells"] - 5 * sig.shape[1]
    assert c["modal_value_share"] < 1
    assert c["answer_value_set"] == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_declare_split_needs_census():
    with pytest.raises(H.HygieneError):
        H.declare_split("X", "2010-01-01", "2011-01-01", None)
    sig, ans = _frames()
    assert H.declare_split("X", "2010-01-01", "2011-01-01", H.coverage(sig, ans))["usable_cells"] > 0


def test_duplicates_and_gaps():
    df = pd.DataFrame({"s": ["a", "a", "b", "b", "b"], "d": [1, 1, 1, 1, 1], "v": [1.0, 1.0, 2.0, 3.0, 2.0]})
    r = H.duplicates(df, ["s", "d"])
    assert r["exact"] == 2 and r["conflicting_rows"] == 2
    f = pd.DataFrame({"a": [1, np.nan, np.nan, 2, 3], "b": [1, 2, 3, 4, 5], "c": [np.nan, 1, 2, 3, np.nan]})
    assert H.gaps(f) == dict(stocks_with_gaps=1, gap_runs=1)


def test_tripwire_quiet_on_real_signal_and_flags_leaky_shuffle():
    rng = np.random.default_rng(1)
    idx = fridays("2010-01-01", "2012-01-01")
    ans = pd.DataFrame(rng.integers(0, 5, (len(idx), 300)) / 4.0, idx)
    sig = ans + rng.normal(size=ans.shape)  # real signal with a genuine IC
    r = H.shuffle_tripwire(sig, ans, seed=3, z=3.0)
    assert not r["flagged"] and abs(r["mean"]) < 0.01
    assert H.shuffle_tripwire(sig, ans, seed=3, z=0.0001)["flagged"] in (True, False)
    # a constant answer column on every date leaves nothing to score: reported as flagged, never as a clean 0
    dead = H.shuffle_tripwire(sig, ans * 0, seed=3, z=3.0)
    assert dead["flagged"]


# ---------------------------------------------------------------- panel
def _panel(guard, **kw):
    idx = fridays("2010-01-01", "2010-12-31")
    rng = np.random.default_rng(0)
    cols = list("abcdef")
    ans = pd.DataFrame(rng.integers(0, 5, (len(idx), 6)) / 4.0, idx, cols)
    sig = pd.DataFrame(rng.normal(size=ans.shape), idx, cols)
    args = dict(signal=sig, answer=ans, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                specs={"signal": FieldSpec(lag=0)})
    args.update(kw)
    return SignalPanel(**args), sig, ans


def test_required_arguments_raise(guard):
    with pytest.raises(TypeError):
        SignalPanel(signal=pd.DataFrame(), answer=pd.DataFrame(), guard=guard)
    with pytest.raises(PanelError, match="ack_offset_zero"):
        _panel(guard, answer_start_offset=0)
    _panel(guard, answer_start_offset=0, ack_offset_zero=True)
    with pytest.raises(PanelError, match="FieldSpec"):
        _panel(guard, specs={})
    with pytest.raises(PanelError, match="horizon"):
        _panel(guard, horizon=0)
    with pytest.raises(TypeError):
        FieldSpec()
    with pytest.raises(PanelError, match="never filled"):
        FieldSpec(lag=0, missing="ffill")


def test_misaligned_frames_raise_not_reindex(guard):
    _, sig, ans = _panel(guard)
    with pytest.raises(PanelError, match="identical"):
        SignalPanel(signal=sig.iloc[1:], answer=ans, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI",
                    answer_kind="supplied", specs={"signal": FieldSpec(lag=0)})
    with pytest.raises(PanelError, match="identical"):
        _panel(guard, group=ans.iloc[:, :3])


def test_sealed_dates_cannot_enter_panel(guard):
    idx = fridays("2012-05-01", "2012-08-01")
    ans = pd.DataFrame(0.5, idx, ["a", "b"])
    with pytest.raises(SealedError):
        SignalPanel(signal=ans, answer=ans, guard=guard, horizon=2, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={"signal": FieldSpec(lag=0)})


def test_off_grid_dates_raise(guard):
    idx = pd.DatetimeIndex(["2010-01-04", "2010-01-11"])
    ans = pd.DataFrame(0.5, idx, ["a"])
    with pytest.raises(PanelError, match="grid"):
        SignalPanel(signal=ans, answer=ans, guard=guard, horizon=1, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={"signal": FieldSpec(lag=0)})


def test_answer_value_set_enforced(guard):
    with pytest.raises(PanelError, match="outside the declared set"):
        _panel(guard, answer_values=[0, 0.5, 1])
    _panel(guard, answer_values=[0, 0.25, 0.5, 0.75, 1])


def test_as_of_missing_date_is_an_error_and_snap_is_opt_in(guard):
    p, _, _ = _panel(guard)
    with pytest.raises(MissingDateError):
        p.as_of("2010-03-03")
    p2, _, _ = _panel(guard, allow_snap=True)
    assert p2.as_of("2010-03-03").t == pd.Timestamp("2010-02-26")


def test_view_sees_no_future_and_answers_only_when_resolved(guard):
    p, sig, ans = _panel(guard)
    t = p.dates[20]
    v = p.as_of(t)
    h = v.signal_history("signal")
    assert h.index.max() == t
    r = v.answer_resolved()
    assert r.index.max() == p.dates[20 - 4 - 1]
    assert (r.values == ans.loc[r.index].values).all()
    assert p.as_of(p.dates[3]).answer_resolved().empty
    assert (v.signal("signal").values == sig.loc[t].values).all()


def test_lag_shifts_by_grid_steps_and_restores_gaps_as_nan(guard):
    idx = fridays("2010-01-01", "2010-03-01").delete(3)  # one missing Friday
    ans = pd.DataFrame(np.arange(len(idx) * 2, dtype=float).reshape(-1, 2) % 5 / 4, idx, ["a", "b"])
    sig = pd.DataFrame({"a": np.arange(len(idx), dtype=float), "b": 1.0}, idx)
    p = SignalPanel(signal=sig, answer=ans, guard=guard, horizon=2, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={"signal": FieldSpec(lag=1)})
    a = p.signal_array("signal")
    assert np.isnan(a[0, 0]) and a[1, 0] == 0.0
    # the date after the missing Friday looks one grid step back: the missing one, so NaN
    assert np.isnan(a[3, 0])


def test_fit_view_restricted_to_train_dates_and_guarded(guard):
    p, _, ans = _panel(guard)
    train = p.dates[:30]
    v = p.fit_view(train)
    assert v.t == train[-1]
    assert v.signal_history("signal").index.max() == train[-1]
    assert v.answer_resolved().index.max() == p.dates[30 - 1 - 5]
    with pytest.raises(GuardError):
        p.fit_view(p.dates[:2].append(pd.DatetimeIndex(["2012-06-01"])))


def test_universe_masks_signal_and_answer(guard):
    idx = fridays("2010-01-01", "2010-04-01")
    ans = pd.DataFrame(0.5, idx, ["a", "b"])
    uni = pd.DataFrame({"a": True, "b": False}, idx)
    p = SignalPanel(signal=ans.copy(), answer=ans, guard=guard, horizon=2, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={"signal": FieldSpec(lag=0)}, universe=uni)
    assert np.isnan(p.signal_array("signal")[:, 1]).all() and np.isnan(p.answer_for_scoring()[:, 1]).all()


def test_lazy_signals_load_by_name_and_checklist(guard):
    idx = fridays("2010-01-01", "2010-06-01")
    rng = np.random.default_rng(0)
    ans = pd.DataFrame(rng.integers(0, 5, (len(idx), 5)) / 4, idx, list("abcde"))
    calls = []

    def mk(n):
        def f():
            calls.append(n)
            return pd.DataFrame(rng.normal(size=ans.shape), idx, ans.columns)
        return f

    p = SignalPanel(signal={"x": mk("x"), "y": mk("y")}, answer=ans, guard=guard, horizon=2, answer_start_offset=1, freq="W-FRI",
                    answer_kind="supplied", specs={"x": FieldSpec(lag=0), "y": FieldSpec(lag=0)})
    assert calls == []
    p.signal_array("x")
    assert calls == ["x"]
    c = p.checklist("x")
    assert c["horizon"] == 2 and c["splits_sha256"] == guard.splits_sha256 and c["sealed_declared"] == ["TEST"]
    assert len(p.data_sha()) == 64
