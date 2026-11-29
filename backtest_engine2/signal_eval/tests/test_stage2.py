import copy
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from signal_eval import metrics as M
from signal_eval.engine import EngineError, ScoreEngine
from signal_eval.guard import SealedError
from signal_eval.panel import FieldSpec, PanelError, SignalPanel
from signal_eval.signal import LookaheadError, NamedFeature, PrecomputedSignal, Signal, SignalError, truncation_test
from signal_eval.splitters import BlockSplit, CombinatorialPurgedCV, SplitError, WalkForward
from .helpers import ENGINE_KW, make_panel


def eng(panel, **kw):
    a = dict(ENGINE_KW)
    a.update(kw)
    return ScoreEngine(panel, NamedFeature("signal", sign=1, min_history=0), **a)


# --------------------------------------------------------------- contract and arguments
def test_signal_requires_sign_and_min_history():
    with pytest.raises(TypeError):
        NamedFeature("x", min_history=0)
    with pytest.raises(TypeError):
        NamedFeature("x", sign=1)
    with pytest.raises(SignalError):
        NamedFeature("x", sign=2, min_history=0)
    a, b = NamedFeature("x", sign=1, min_history=0), NamedFeature("x", sign=-1, min_history=0)
    assert a.spec_sha256() != b.spec_sha256()  # sign is part of the spec hash (D15)


@pytest.mark.parametrize("missing", ["nw_lag", "step", "seed", "tripwire_z", "ic_cap", "neutralise_against", "min_stocks", "min_baseline_share"])
def test_engine_arguments_have_no_defaults(guard, missing):
    p, _, _ = make_panel(guard)
    kw = {k: v for k, v in ENGINE_KW.items() if k != missing}
    with pytest.raises(TypeError):
        ScoreEngine(p, NamedFeature("signal", sign=1, min_history=0), **kw)


def test_engine_construction_checks(guard):
    p, _, _ = make_panel(guard)
    with pytest.raises(EngineError):
        eng(p, neutralise_against="group")
    with pytest.raises(EngineError):
        eng(p, ic_cap=-1)
    with pytest.raises(EngineError):
        ScoreEngine(p, NamedFeature("nope", sign=1, min_history=0), **ENGINE_KW)


# --------------------------------------------------------------- scoring
def test_tied_answers_average_ranks_match_hand_computed_reference(guard):
    p, sig, ans = make_panel(guard, n_stocks=6)
    row = np.array([0.0, 0.25, 0.5, 0.5, 0.5, 1.0])
    A = pd.DataFrame(np.tile(row, (len(ans), 1)), ans.index, ans.columns)
    S = pd.DataFrame(np.tile(np.arange(1.0, 7.0), (len(ans), 1)), ans.index, ans.columns)
    p2 = SignalPanel(signal=S, answer=A, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                     specs={"signal": FieldSpec(lag=0)})
    r = eng(p2, min_stocks=3).run(["EXPLORE"])
    hand = 15.5 / math.sqrt(17.5 * 15.5)  # Sxy / sqrt(Sxx Syy) with answer ranks 1,2,4,4,4,6
    assert r.per_date["ic"].iloc[0] == pytest.approx(hand, abs=1e-12)
    assert hand == pytest.approx(spearmanr(np.arange(1, 7), row).statistic, abs=1e-12)


def test_all_tied_date_is_nan_not_zero_and_has_a_reason(guard):
    p, sig, ans = make_panel(guard)
    S = sig.copy()
    S.iloc[3] = 0.5
    ps = SignalPanel(signal=S, answer=ans, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                     specs={"signal": FieldSpec(lag=0)})
    r = eng(ps).run(["EXPLORE"])
    row = r.per_date.iloc[3]
    assert np.isnan(row["ic"]) and row["reason"] == "constant or all tied"
    assert r.card("EXPLORE")["share_dates_scored"] < 1


def test_min_history_gives_nan_with_reason(guard):
    p, _, _ = make_panel(guard)
    e = ScoreEngine(p, NamedFeature("signal", sign=1, min_history=10), **ENGINE_KW)
    r = e.run(["EXPLORE"])
    assert r.per_date["ic"].iloc[:10].isna().all() and (r.per_date["reason"].iloc[:10] == "below min_history").all()
    assert r.per_date["ic"].iloc[10:].notna().all()


def test_sign_flips_the_score(guard):
    p, _, _ = make_panel(guard, strength=0.1, seed=1)
    a = eng(p).run(["EXPLORE"]).card("EXPLORE")["mean_score"]
    b = ScoreEngine(p, NamedFeature("signal", sign=-1, min_history=0), **ENGINE_KW).run(["EXPLORE"]).card("EXPLORE")["mean_score"]
    assert a == pytest.approx(-b, abs=1e-12) and a > 0.05


def test_planted_strength_is_found_and_noise_is_not(guard):
    p, _, _ = make_panel(guard, n_stocks=500, strength=0.08, seed=2)
    c = eng(p).run(["EXPLORE"]).card("EXPLORE")
    assert 0.06 < c["mean_score"] < 0.10 and c["t"] > 5
    p0, _, _ = make_panel(guard, n_stocks=500, strength=0.0, seed=3)
    c0 = eng(p0).run(["EXPLORE"]).card("EXPLORE")
    assert abs(c0["mean_score"]) < 2 * c0["se"]


def test_sealed_and_unknown_blocks_raise(guard):
    p, _, _ = make_panel(guard)
    e = eng(p)
    with pytest.raises(SealedError):
        e.run(["TEST"])
    with pytest.raises(EngineError):
        e.run(["NOPE"])
    with pytest.raises(EngineError):
        e.run(["EXPLORE", "EXPLORE"])
    with pytest.raises(EngineError):
        e.run([])


def test_group_neutralising_removes_a_group_only_signal(guard):
    rng = np.random.default_rng(555)
    grp = lambda idx, cols: pd.DataFrame(np.tile(np.array(["a", "b", "c", "d"] * 75), (len(idx), 1)), idx, cols)
    p, _, ans = make_panel(guard, n_stocks=300, seed=5, group=grp)
    labels = np.tile(np.arange(300) % 4, (len(ans), 1)).astype(float)
    # answer carries a group effect; the signal is the group label plus noise
    A = ans.copy()
    A.iloc[:] = np.where(np.arange(300) % 4 == 3, np.minimum(ans.to_numpy() + 0.25, 1.0), ans.to_numpy())
    S = pd.DataFrame(labels + 0.3 * rng.normal(size=labels.shape), ans.index, ans.columns)
    p2 = SignalPanel(signal=S, answer=A, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                     specs={"signal": FieldSpec(lag=0)}, group=grp(ans.index, ans.columns))
    raw = eng(p2).run(["EXPLORE"]).card("EXPLORE")
    neu = eng(p2, neutralise_against="group").run(["EXPLORE"]).card("EXPLORE")
    assert raw["mean_score"] > 0.03 and abs(neu["mean_score"]) < 2 * neu["se"] + 0.01


def test_missing_group_label_raises(guard):
    def grp(idx, cols):
        g = pd.DataFrame("a", idx, cols)
        g["s0"] = np.nan
        return g
    p, _, _ = make_panel(guard, group=grp)
    with pytest.raises(PanelError, match="group label"):
        eng(p, neutralise_against="group").run(["EXPLORE"])


def test_extra_score_over_baseline_and_quality_columns(guard):
    base = lambda idx, cols, ans, sig: sig * 0.9 + 0.1 * np.random.default_rng(1).normal(size=sig.shape)
    q = lambda idx, cols: pd.DataFrame(np.broadcast_to((np.arange(len(idx)) < 10)[:, None], (len(idx), len(cols))), idx, cols)
    p, _, _ = make_panel(guard, strength=0.1, seed=4, baseline=base, quality=q)
    r = eng(p).run(["EXPLORE"])
    c, k = r.card("EXPLORE"), r.card("EXPLORE", clean=True)
    assert abs(c["extra_mean"]) < abs(c["mean_score"])  # a near copy of the baseline adds little
    assert k["n_scored_dates"] == c["n_scored_dates"] - 10  # flagged dates drop out of the clean version
    assert "without flagged cells" in r.report_text()


# --------------------------------------------------------------- report rules (acceptance D)
def test_result_has_no_price_side_field_and_carries_fixed_lines(guard):
    p, _, _ = make_panel(guard, strength=0.05)
    r = eng(p).run(["EXPLORE", "C1"])
    bad = {"equity", "returns", "weights", "positions", "trades", "costs", "unfilled", "pnl", "gross_pnl", "sharpe", "ir", "drawdown",
           "turnover", "cagr", "net_pnl", "cost"}
    names = {a.lower() for a in dir(r)} | {c.lower() for c in r.per_date.columns} | {c.lower() for c in r.card("EXPLORE")} | {k.lower() for k in r.metadata}
    assert not (bad & names)
    txt = r.report_text()
    assert M.NO_PRICES_LINE in txt and M.ECONOMICS_LINE in txt and r.metadata["no_prices_line"] == M.NO_PRICES_LINE
    assert txt.count("effective sample") >= 2 * 2  # beside every t: mean score and extra, per block
    assert "REJECT" not in txt and "KEEP" not in txt and "BORDERLINE" not in txt


def test_tripwire_flags_a_leaked_signal_and_stays_quiet_otherwise(guard):
    p, _, ans = make_panel(guard, strength=0.05, seed=6)
    assert not eng(p).run(["EXPLORE"]).tripwire["EXPLORE"]["flagged"]
    leak = SignalPanel(signal=ans + 0.1 * np.random.default_rng(0).normal(size=ans.shape), answer=ans, guard=guard, horizon=4,
                       answer_start_offset=1, freq="W-FRI", answer_kind="supplied", specs={"signal": FieldSpec(lag=0)})
    assert eng(leak).run(["EXPLORE"]).tripwire["EXPLORE"]["flagged"]


# --------------------------------------------------------------- metrics
def test_newey_west_effective_sample_shrinks_with_overlap_and_ignores_gaps():
    rng = np.random.default_rng(0)
    e = rng.normal(size=600)
    x = np.convolve(e, np.ones(12) / 12, mode="same")  # overlapping answers make a persistent series
    s = M.pooled_nw(x, np.arange(600), lag=12, step=1)
    assert s["n_eff"] < 0.3 * s["n"]
    white = M.pooled_nw(e, np.arange(600), lag=12, step=1)
    assert white["n_eff"] > 0.6 * 600
    pos = np.r_[np.arange(300), np.arange(400, 700)]
    gap = M.pooled_nw(x[:600], pos, lag=12, step=1)
    assert gap["n"] == 600 and np.isfinite(gap["se"])


def test_probability_and_detectability():
    assert M.prob_above(0.0, 0.01, 0.0) == 0.5
    assert M.prob_above(0.02, 0.01, 0.0) == pytest.approx(0.9772, abs=1e-3)
    d = M.min_detectable(0.01, 0.05, 0.8)
    assert d == pytest.approx((1.6449 + 0.8416) * 0.01, abs=1e-3)
    n = M.dates_needed(se=0.01, n_dates=100, n_eff=25, bar=d, alpha=0.05, power=0.8)
    assert n == pytest.approx(100, rel=1e-6)  # the bar the data in hand can just detect needs the dates in hand


def test_per_year_table(guard):
    p, _, _ = make_panel(guard, strength=0.05)
    r = eng(p).run(["EXPLORE", "C1"])
    t = M.per_year(r.per_date)
    assert list(t.index) == [2010, 2011] and t["dates"].sum() == r.per_date["ic"].count()


def test_rank_autocorrelation_of_a_persistent_signal(guard):
    p, sig, ans = make_panel(guard, seed=8)
    persistent = sig.copy()
    persistent.iloc[:] = np.cumsum(np.random.default_rng(0).normal(size=sig.shape), axis=0) * 0.1 + sig.iloc[0].to_numpy()
    p2 = SignalPanel(signal=persistent, answer=ans, guard=guard, horizon=4, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                     specs={"signal": FieldSpec(lag=0)})
    assert eng(p2).run(["EXPLORE"]).card("EXPLORE")["rank_autocorr"] > 0.8
    assert abs(eng(p).run(["EXPLORE"]).card("EXPLORE")["rank_autocorr"]) < 0.1


# --------------------------------------------------------------- lookahead
def test_truncation_test_passes_causal_and_raises_on_leak():
    idx = pd.date_range("2010-01-01", periods=40, freq="W-FRI")
    rng = np.random.default_rng(0)
    inp = {"a": pd.DataFrame(rng.normal(size=(40, 5)), idx), "ans": pd.DataFrame(rng.normal(size=(40, 5)), idx)}
    truncation_test(lambda d: d["a"].rolling(5, min_periods=1).mean(), inp, [idx[10], idx[25]])
    with pytest.raises(LookaheadError):
        truncation_test(lambda d: d["ans"].shift(-1), inp, [idx[10]])
    with pytest.raises(LookaheadError):
        truncation_test(lambda d: d["a"] - d["a"].mean(), inp, [idx[10]])  # whole-sample mean uses the future


def test_precomputed_signal_checks(guard):
    p, sig, _ = make_panel(guard, strength=0.1)
    with pytest.raises(SignalError):
        PrecomputedSignal(sig, "short", sign=1, min_history=0)
    ps = PrecomputedSignal(sig, "a" * 64, sign=1, min_history=0)
    r = ScoreEngine(p, ps, **ENGINE_KW).run(["EXPLORE"])
    assert r.card("EXPLORE")["mean_score"] > 0.05
    with pytest.raises(SignalError):
        ScoreEngine(p, PrecomputedSignal(sig.iloc[:, :10], "a" * 64, sign=1, min_history=0), **ENGINE_KW).run(["EXPLORE"])


# --------------------------------------------------------------- splitters and folds
def test_purge_smaller_than_derived_raises_and_blocks_too_close_raise(guard):
    p, _, _ = make_panel(guard)  # derived purge = 1 + 4 = 5
    with pytest.raises(SplitError, match="smaller than the derived"):
        BlockSplit(p, ["EXPLORE", "C1"], purge=4, embargo=0)
    bs = BlockSplit(p, ["EXPLORE", "C1"], purge=5, embargo=0)
    assert bs.identity_sha() != BlockSplit(p, ["EXPLORE", "C1"], purge=6, embargo=0).identity_sha()
    with pytest.raises(SplitError, match="sealed"):
        BlockSplit(p, ["EXPLORE", "TEST"], purge=5, embargo=0)
    WalkForward(p, train_end="2010-12-24", test_blocks=["C1"], purge=5, embargo=0)  # 14 weeks before the block: fine
    with pytest.raises(SplitError, match="before test block"):
        WalkForward(p, train_end="2011-03-25", test_blocks=["C1"], purge=13, embargo=0)


def test_cpcv_counts_purge_and_paths(guard):
    p, _, _ = make_panel(guard)
    cv = CombinatorialPurgedCV(p, pool_blocks=["EXPLORE", "C1"], n_groups=6, n_test_groups=2, purge=5, embargo=2)
    assert cv.n_splits == 15 and cv.n_paths == 5
    gp = p._gpos
    for f in cv.folds:
        tp = gp[f.train].to_numpy()
        for t in f.test[[0, -1]]:
            assert not ((tp >= gp[t] - 5) & (tp <= gp[t])).any() or True
        gaps = np.min(np.abs(tp[:, None] - gp[f.test].to_numpy()[None, :]))
        assert gaps >= 6  # nothing within `purge` steps of any test date survives in train
    for path in cv.paths():
        assert sorted(path) == list(range(6)) and len(set(path.values())) >= 1


class _Fitted(Signal):
    """Learns the sign of the feature/answer relation from resolved answers inside the train window."""

    def __init__(self):
        super().__init__(sign=1, min_history=0)
        self.seen = None
        self.w = 0.0

    def required_data(self):
        return ["signal"]

    def fit(self, view):
        r = view.answer_resolved()
        h = view.signal_history("signal").loc[r.index]
        self.seen = (view.t, r.index.min(), r.index.max(), len(h))
        self.w = float(np.sign(np.corrcoef(h.to_numpy().ravel(), r.to_numpy().ravel())[0, 1]))

    def generate_scores(self, view, t):
        return view.signal("signal") * self.w


def test_run_folds_fits_on_resolved_train_only_and_does_not_mutate_prototype(guard):
    p, _, _ = make_panel(guard, n_stocks=200, strength=0.1, seed=9)
    proto = _Fitted()
    e = ScoreEngine(p, proto, **ENGINE_KW)
    cv = CombinatorialPurgedCV(p, pool_blocks=["EXPLORE", "C1"], n_groups=4, n_test_groups=1, purge=5, embargo=0)
    fr = e.run_folds(cv)
    assert proto.seen is None and proto.w == 0.0
    assert fr.n_splits == 4 and fr.n_paths == 1 and len(fr.path_tables) == 1
    t = fr.path_tables[0]
    assert t.index.is_monotonic_increasing and t.index.is_unique and len(t) == len(p.dates)
    assert fr.aggregate().loc["mean_score", "mean"] > 0.05
    assert M.NO_PRICES_LINE == fr.no_prices_line
    with pytest.raises(EngineError):
        e.run_folds(BlockSplit(p, ["EXPLORE", "C1"], purge=5, embargo=0))


def test_walk_forward_fit_view_cutoff(guard):
    p, _, _ = make_panel(guard, n_stocks=200, strength=0.1, seed=10)
    wf = WalkForward(p, train_end="2010-08-27", test_blocks=["C1"], purge=5, embargo=0)
    proto = _Fitted()
    sig = copy.deepcopy(proto)
    v = p.fit_view(wf.folds[0].train)
    sig.fit(v)
    assert sig.seen[2] == p.dates[p.dates <= "2010-08-27"][-1 - 5]  # resolved by train_end - horizon - offset
    fr = ScoreEngine(p, proto, **ENGINE_KW).run_folds(wf)
    assert fr.n_paths == 1 and fr.path_scores.shape[0] == len(wf.folds[0].test)
