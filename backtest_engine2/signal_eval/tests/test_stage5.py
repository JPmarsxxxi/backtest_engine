import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from signal_eval import correlation as C
from signal_eval import winners as W
from signal_eval.engine import ScoreEngine
from signal_eval.pipeline import clamp as CL
from signal_eval.pipeline import construct as CO
from signal_eval.pipeline import decay as DE
from signal_eval.pipeline import neutralise as NE
from signal_eval.pipeline import rank as RK
from signal_eval.pipeline import shape as SH
from signal_eval.pipeline import ts_transform as TS
from signal_eval.pipeline import universe as UN
from signal_eval.signal import LookaheadError
from .helpers import ENGINE_KW, make_panel


def frame(rows, cols=None):
    a = np.array(rows, float)
    return pd.DataFrame(a, pd.date_range("2024-01-05", periods=len(a), freq="W-FRI"), cols or [f"s{i}" for i in range(a.shape[1])])


# ------------------------------------------------------------------ universe
def test_universe_top_n_keeps_ties_and_skips_nan():
    f = frame([[5, 4, 4, 1, np.nan], [1, 2, 3, 4, 5]])
    m = UN.top_n(f, 2)
    assert m.iloc[0].tolist() == [True, True, True, False, False]  # tie at the cutoff kept
    assert m.iloc[1].tolist() == [False, False, False, True, True]
    assert UN.breadth(m).tolist() == [3, 2]
    ans = frame([[0.5] * 5, [0.5] * 5])
    assert UN.apply_mask(m, ans).isna().sum().sum() == 5  # the answer is masked too
    with pytest.raises(ValueError):
        UN.check(pd.DataFrame([[False, False]]))
    with pytest.raises(ValueError):
        UN.top_n(f, 0)


# ------------------------------------------------------------------ clamp
def test_clamp_trailing_flags_outlier_and_never_touches_answer():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.normal(size=(60, 3)), pd.date_range("2024-01-05", periods=60, freq="W-FRI"))
    f.iloc[40, 0] = 50.0
    out, flag = CL.clamp_time(f, k=3.0, window=20, role="feature")
    assert flag.iloc[40, 0] and out.iloc[40, 0] < 10 and out.notna().sum().sum() == f.notna().sum().sum()
    assert flag.iloc[:20].sum().sum() == 0  # warm-up cells are left alone
    with pytest.raises(ValueError, match="answer"):
        CL.clamp_time(f, k=3.0, window=20, role="answer")
    with pytest.raises(TypeError):
        CL.clamp_time(f, role="feature")
    o2, f2 = CL.clamp_cross(frame([[1, 2, 3, 100.0]] * 3), k=1.0, role="feature")
    assert f2.iloc[0, 3] and o2.iloc[0, 3] < 100


def test_clamp_reads_zero_on_bounded_ranks():
    f = pd.DataFrame(np.random.default_rng(1).integers(0, 5, (80, 4)) / 4.0, pd.date_range("2024-01-05", periods=80, freq="W-FRI"))
    assert CL.clamp_time(f, k=5.0, window=24, role="feature")[1].sum().sum() == 0


# ------------------------------------------------------------------ construct
def test_feature_change_and_composite_match_manual():
    f = frame([[1, 2, 3], [2, 4, 9], [3, 3, 3]])
    assert CO.feature_change(f, 1).iloc[1].tolist() == [1, 2, 6] and CO.feature_change(f, 1).iloc[0].isna().all()
    a, b = frame([[1, 2, 3], [3, 2, 1]]), frame([[3, 2, 1], [1, 2, 3]])
    cb = CO.CompositeBuilder(2, a.index, a.columns)
    cb.add(a, +1)
    cb.add(b, -1)
    r = cb.result()
    assert np.allclose(r.iloc[0], [(-1 - 1) / 2, 0, (1 + 1) / 2]) and np.allclose(r.iloc[1], [1, 0, -1])
    with pytest.raises(ValueError):
        CO.CompositeBuilder(3, a.index, a.columns).result()
    with pytest.raises(ValueError):
        cb.add(a.iloc[:1], 1)


def test_custom_signal_runs_in_the_engine(guard):
    p, _, _ = make_panel(guard, strength=0.1, seed=11)
    s = CO.CustomSignal(lambda v: v.signal("signal"), "plain", sign=1, min_history=0, chosen_from="cell_03")
    assert ScoreEngine(p, s, **ENGINE_KW).run(["EXPLORE"]).card("EXPLORE")["mean_score"] > 0.05
    assert "chosen_from" in s.spec()["params"]


# ------------------------------------------------------------------ ts_transform
def test_ts_transforms():
    f = frame([[1.0], [2.0], [3.0], [4.0], [5.0]])
    z = TS.ts_zscore(f, d=3, min_obs=3)
    assert z.iloc[:2, 0].isna().all() and z.iloc[2, 0] == pytest.approx(1.0)
    assert TS.ts_rank(f, d=3, min_obs=3).iloc[2:, 0].tolist() == [1.0, 1.0, 1.0]
    assert TS.ts_scale(f, d=3, min_obs=3).iloc[2:, 0].tolist() == [1.0, 1.0, 1.0]
    flat = frame([[2.0]] * 5)
    assert TS.ts_zscore(flat, d=3, min_obs=3).isna().all().all() and TS.ts_scale(flat, d=3, min_obs=3).isna().all().all()
    g = frame([[1.0], [np.nan], [3.0], [4.0], [5.0]])
    assert TS.ts_zscore(g, d=3, min_obs=3).iloc[2, 0] != TS.ts_zscore(g, d=3, min_obs=3).iloc[2, 0]  # only 2 valid: NaN
    assert not np.isnan(TS.ts_zscore(g, d=3, min_obs=2).iloc[2, 0])
    q = TS.ts_quantile(frame([[1.0], [2.0], [3.0], [2.5]]), d=3, min_obs=3, driver="gaussian")
    assert np.isfinite(q.iloc[3, 0])
    with pytest.raises(ValueError):
        TS.ts_zscore(f, d=1, min_obs=2)
    with pytest.raises(TypeError):
        TS.ts_zscore(f, d=3)
    with pytest.raises(ValueError):
        TS.ts_quantile(f, d=3, min_obs=3, driver="x")


# ------------------------------------------------------------------ rank
def test_rank_options():
    f = frame([[3, 1, 2, 2, 10.0]])
    with pytest.raises(TypeError):
        RK.winsor_scale(f)
    with pytest.raises(ValueError):
        RK.winsor_scale(f, low_pct=0.9, high_pct=0.1)
    w = RK.winsor_scale(f, low_pct=0.0, high_pct=1.0)
    assert w.iloc[0].min() == -1 and w.iloc[0].max() == 1
    o = RK.ordinal(f).iloc[0]
    assert o.tolist() == [pytest.approx(x) for x in [0.5, -1.0, -0.25, -0.25, 1.0]]  # tied pair shares the mean rank
    assert RK.ordinal(frame([[7, 7, 7.0]])).iloc[0].tolist() == [0, 0, 0]
    assert RK.ordinal(frame([[np.nan, 5.0, np.nan]])).iloc[0].tolist()[1] == 0
    g = RK.gauss_rank(frame([[1, 2, 3.0]])).iloc[0]
    assert g.iloc[0] == pytest.approx(-g.iloc[2]) and g.iloc[1] == pytest.approx(0)
    assert RK.pinned_share(w).iloc[0] == pytest.approx(2 / 5)


# ------------------------------------------------------------------ neutralise
def test_neutralise_group_market_and_regression():
    rng = np.random.default_rng(2)
    sig = pd.DataFrame(rng.normal(size=(5, 12)), pd.date_range("2024-01-05", periods=5, freq="W-FRI"))
    lab = pd.DataFrame(np.tile(np.array(list("aabbbcccdddd")), (5, 1)), sig.index, sig.columns)
    out = NE.group(sig, lab, proportion=1.0)
    assert NE.check_group_sums(out, lab, 1e-9)
    half = NE.group(sig, lab, proportion=0.5)
    assert np.allclose(half, sig - 0.5 * (sig - out))
    with pytest.raises(TypeError):
        NE.group(sig, lab)
    with pytest.raises(ValueError):
        NE.group(sig, lab, proportion=0.0)
    bad = lab.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="no group label"):
        NE.group(sig, bad, proportion=1.0)
    m = NE.market(sig, proportion=1.0)
    assert np.allclose(m.mean(axis=1), 0)
    x = pd.DataFrame(rng.normal(size=sig.shape), sig.index, sig.columns)
    s2 = sig + 2 * x
    r = NE.regress(s2, {"x": x}, proportion=1.0)
    assert NE.check_orthogonal(r, {"x": x}, 1e-9)
    assert np.allclose(NE.regress(s2, {"x": x}, proportion=0.5), s2 - 0.5 * (s2 - r))
    b = NE.bucket(x, 3)
    assert set(b.stack().unique()) <= {0.0, 1.0, 2.0}


# ------------------------------------------------------------------ shape
def test_hump_trade_when_and_turnover_effect():
    f = frame([[1.0], [1.05], [1.5], [1.52]])
    h = SH.hump(f, threshold=0.2)
    assert h.iloc[:, 0].tolist() == [1.0, 1.0, 1.5, 1.5]
    with pytest.raises(ValueError):
        SH.hump(f, threshold=0)
    idx = pd.date_range("2024-01-05", periods=6, freq="W-FRI")
    inputs = {"x": pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6]}, idx)}
    trig_b = lambda d: d["x"] > 2.5
    exit_b = lambda d: d["x"] > 4.5
    sig = pd.DataFrame({"a": [10.0, 20, 30, 40, 50, 60]}, idx)
    out = SH.trade_when(sig, trig_b(inputs), exit_b(inputs), trigger_build=trig_b, exit_build=exit_b, inputs=inputs, cuts=[idx[2], idx[4]])
    assert out["a"].isna().tolist() == [True, True, False, False, True, True]  # exit wins on the dates where both fire
    assert out["a"].iloc[2] == 30 and out["a"].iloc[3] == 40
    leaky = lambda d: d["x"].shift(-1) > 2.5
    with pytest.raises(LookaheadError):
        SH.trade_when(sig, leaky(inputs), exit_b(inputs), trigger_build=leaky, exit_build=exit_b, inputs=inputs, cuts=[idx[2]])
    with pytest.raises(ValueError, match="not what"):
        SH.trade_when(sig, trig_b(inputs) | True, exit_b(inputs), trigger_build=trig_b, exit_build=exit_b, inputs=inputs, cuts=[idx[2]])
    assert SH.held_share(out).iloc[3] == 0.0 and SH.held_share(sh := h).iloc[1] == 1.0


def test_decay_smooths_and_costs_score_but_gains_persistence(guard):
    p, sig, ans = make_panel(guard, strength=0.15, seed=12)
    sm = DE.decay(sig, method="ema", window=6, min_obs=1)
    r = SH.turnover_effect(sig, sm, ans)
    assert r["autocorr_gain"] > 0.3 and "score_lost" in r


def test_decay_methods_exact_and_gaps():
    f = frame([[10.0], [20.0], [30.0], [40.0]])
    assert DE.decay(f, method="sma", window=3, min_obs=3).iloc[2:, 0].tolist() == [20.0, 30.0]
    lin = DE.decay(f, method="linear", window=3, min_obs=3).iloc[2:, 0].tolist()
    assert lin == [pytest.approx(140 / 6), pytest.approx(200 / 6)]
    e = DE.decay(frame([[1.0], [2.0], [3.0], [4.0]]), method="ema", window=3, min_obs=1)
    assert e.iloc[3, 0] == pytest.approx(3.125)
    g = frame([[1.0], [np.nan], [np.nan], [4.0], [5.0]])
    assert np.isnan(DE.decay(g, method="sma", window=3, min_obs=2).iloc[3, 0])  # one valid value in the window
    with pytest.raises(TypeError):
        DE.decay(f, method="sma", window=3)
    with pytest.raises(ValueError):
        DE.decay(f, method="bogus", window=3, min_obs=1)


def test_staleness_curve_falls_for_a_fast_signal_and_is_guarded(guard):
    p, sig, _ = make_panel(guard, strength=0.15, seed=13)
    d = guard.dates_of("EXPLORE", p.dates)
    s = DE.staleness_curve(p, "signal", d, 3)
    assert s.iloc[0] > 0.1 and abs(s.iloc[2]) < 0.05
    with pytest.raises(Exception):
        DE.staleness_curve(p, "signal", pd.DatetimeIndex(["2012-06-01"]), 2)


# ------------------------------------------------------------------ correlation
def test_correlations_and_null_level(guard):
    p, sig, ans = make_panel(guard, n_stocks=200, strength=0.1, seed=14)
    other = sig * 0.5 + 0.5 * np.random.default_rng(3).normal(size=sig.shape)
    assert C.score_corr(sig, sig, d=20) == pytest.approx(1.0)
    assert 0.2 < C.score_corr(sig, other, d=20) < 0.9
    assert C.change_corr(sig, sig, d=20) == pytest.approx(1.0)
    ic = pd.Series(np.random.default_rng(1).normal(size=100))
    assert C.ic_series_corr(ic, ic, method="pearson") == pytest.approx(1.0)
    assert C.ic_series_corr(ic, ic, method="sign") == pytest.approx(1.0)
    assert C.ic_series_corr(ic, ic, method="temporal") == pytest.approx(1.0)
    assert C.ic_series_corr(ic, -ic, method="block_mean", block=5) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        C.ic_series_corr(ic, ic, method="block_mean")
    nl = C.ic_corr_by_chance(ans, sig, other, reps=30, seed=1)
    assert abs(nl["mean"]) < 0.1 and nl["lo"] < nl["hi"]


def test_compare_empty_pool_thresholds_and_no_verdict_words(guard):
    p, sig, ans = make_panel(guard, n_stocks=150, strength=0.1, seed=15)
    ic = pd.Series(np.random.default_rng(0).normal(size=len(sig)), sig.index)
    kw = dict(answer=ans, d=20, block=4, thresholds=dict(score=0.7, change=0.7, ic_pearson=0.7), null_reps=10, seed=1)
    r = C.compare(sig, ic, {}, baseline_scores=sig * 2, **kw)
    assert r["uniqueness"] == C.EMPTY_POOL and r["baseline"]["score_corr"] == pytest.approx(1.0)
    pool = {"w1": dict(scores=sig * 0.9, ic=ic)}
    r2 = C.compare(sig, ic, pool, **kw)
    assert r2["pool"]["w1"]["score"] == pytest.approx(1.0) and r2["pool"]["w1"]["against_thresholds"]["score"].startswith("above")
    text = json.dumps(r2, default=str)
    assert not any(w in text for w in ("REJECT", "KEEP", "BORDERLINE"))
    with pytest.raises(ValueError, match="thresholds"):
        C.compare(sig, ic, pool, **dict(kw, thresholds={"score": 0.7}))
    with pytest.raises(TypeError):
        C.compare(sig, ic, pool, answer=ans, d=20, block=4, null_reps=10, seed=1)


# ------------------------------------------------------------------ winners
CARD = {k: "x" for k in W.REQUIRED} | {"spec_sha256": "a" * 64}


def test_promotion_needs_explicit_say_full_card_and_never_overwrites(tmp_path, guard):
    root = tmp_path / "winners"
    root.mkdir()
    p, sig, _ = make_panel(guard, strength=0.1)
    ic = pd.Series(np.arange(len(sig), dtype=float), sig.index)
    with pytest.raises(W.PromotionError, match="explicit"):
        W.promote(str(root), "2026-11-03", "idea", confirm=False, card=CARD, scores=sig, ic_series=ic)
    with pytest.raises(W.PromotionError, match="missing"):
        W.promote(str(root), "2026-11-03", "idea", confirm=True, card={"idea": "x"}, scores=sig, ic_series=ic)
    assert not list(root.iterdir())
    f = W.promote(str(root), "2026-11-03", "idea", confirm=True, card=CARD, scores=sig, ic_series=ic)
    names = sorted(x.name for x in __import__("pathlib").Path(f).iterdir())
    assert names == ["alpha_card.md", "ic_series.parquet", "scores.parquet"]  # no pnl or positions without a hand-off
    card = open(f + "/alpha_card.md", encoding="utf-8").read()
    assert "no prices, no costs, no capacity: not evidence a strategy makes money" in card and "UNTESTED: needs prices" in card
    assert pq.read_schema(f + "/scores.parquet").metadata[b"spec_sha256"] == b"a" * 64
    with pytest.raises(W.PromotionError, match="exists"):
        W.promote(str(root), "2026-11-03", "idea", confirm=True, card=CARD, scores=sig, ic_series=ic)
    pool = W.load_pool(str(root))
    assert list(pool) == ["2026-11-03_idea"] and pool["2026-11-03_idea"]["scores"].shape == sig.shape
    assert W.load_pool(str(root / "none")) == {}
