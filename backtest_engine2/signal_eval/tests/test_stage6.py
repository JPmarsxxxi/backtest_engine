import json

import numpy as np
import pandas as pd
import pytest

from backtest.costs import Commission, CompositeCostModel
from backtest.risk.config import RiskConfig
from signal_eval import handoff as HO
from signal_eval.guard import Guard, SealedError
from signal_eval.panel import FieldSpec, SignalPanel
from .conftest import fridays

NOCAP = RiskConfig(max_position=None, max_gross=1.0, max_net=1.0)
SPEC = "c" * 64


def small(guard, spec_lag=0):
    idx = fridays("2010-01-01", "2010-01-22")  # 4 Fridays
    ans = pd.DataFrame({"A": [0.5] * 4, "B": [0.5] * 4}, idx)
    sc = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan], "B": [-1.0, np.nan, np.nan, np.nan]}, idx)
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0], "B": [100.0, 90.0, 81.0, 81.0]}, idx)
    p = SignalPanel(signal=ans.copy(), answer=ans, guard=guard, horizon=1, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={"signal": FieldSpec(lag=spec_lag)})
    return p, sc, prices


def kw(p, sc, prices, **over):
    a = dict(panel=p, scores=sc, prices=prices, spec_sha256=SPEC, execution_delay=0, rebalance="on_score_dates", positive_scores="centre",
             risk=NOCAP, costs=CompositeCostModel([Commission(bps=10.0)]), initial_capital=1000.0)
    a.update(over)
    return a


def test_scores_to_weights_centres_normalises_and_flags_all_positive():
    idx = fridays("2010-01-01", "2010-01-15")
    sc = pd.DataFrame({"A": [3.0, 1.0, np.nan], "B": [1.0, 2.0, np.nan], "C": [2.0, 3.0, np.nan]}, idx)
    w, flagged = HO.scores_to_weights(sc, positive_scores="centre")
    assert np.allclose(w.iloc[0], [0.5, -0.5, 0.0]) and np.allclose(w.abs().sum(1).iloc[:2], 1) and w.iloc[2].isna().all()
    assert list(flagged) == list(idx[:2])  # both dates are all-positive
    lo, _ = HO.scores_to_weights(sc, positive_scores="long_only")
    assert np.allclose(lo.iloc[0], np.array([3, 1, 2]) / 6) and (lo.iloc[:2] >= 0).all().all()
    with pytest.raises(TypeError):
        HO.scores_to_weights(sc)
    with pytest.raises(HO.HandoffError):
        HO.scores_to_weights(sc, positive_scores="other")


def test_scores_to_weights_to_engine_reproduces_hand_computed_pnl(guard):
    p, sc, prices = small(guard)
    out = HO.run_engine(**kw(p, sc, prices))
    pnl = out["result"].equity_curve.iloc[-1] - 1000.0
    # enter 500 long A / 500 short B at t0 (commission 10 bps of 1000 traded = 1.0); A +10 percent twice, B -10 percent twice:
    # gross = 50 + 55 + (-(-50) ... ) -> positions 605 and -405, cash 999, equity 1199
    assert pnl == pytest.approx(199.0, abs=1e-9)
    assert out["spec_sha256"] == SPEC and out["weights"].shape[0] == 1
    assert out["result"].costs.sum() == pytest.approx(1.0)


def test_execution_delay_moves_the_entry(guard):
    p, sc, prices = small(guard)
    out = HO.run_engine(**kw(p, sc, prices, execution_delay=1))
    # entry at t1 prices (A 110, B 90): positions 500 / -500 at t1, then A x1.1, B x0.9 -> 550 / -450; equity 999 + 100 = 1099
    assert out["result"].equity_curve.iloc[-1] == pytest.approx(1099.0, abs=1e-9)
    with pytest.raises(HO.HandoffError, match="past the last"):
        HO.run_engine(**kw(p, sc, prices, execution_delay=4))


def test_cost_model_is_required_and_other_arguments_have_no_defaults(guard):
    p, sc, prices = small(guard)
    with pytest.raises(HO.HandoffError, match="CompositeCostModel"):
        HO.run_engine(**kw(p, sc, prices, costs=None))
    with pytest.raises(HO.HandoffError, match="CompositeCostModel"):
        HO.run_engine(**kw(p, sc, prices, costs=CompositeCostModel([])))
    for missing in ("execution_delay", "rebalance", "positive_scores", "risk", "costs", "initial_capital", "spec_sha256"):
        a = kw(p, sc, prices)
        a.pop(missing)
        with pytest.raises(TypeError):
            HO.run_engine(**a)
    with pytest.raises(HO.HandoffError, match="on_score_dates"):
        HO.run_engine(**kw(p, sc, prices, rebalance="daily"))


def test_sealed_price_date_raises_and_window_cut_helper(guard):
    p, sc, prices = small(guard)
    extra = pd.DataFrame({"A": [130.0], "B": [70.0]}, pd.DatetimeIndex(["2012-06-01"]))
    with pytest.raises(SealedError):
        HO.run_engine(**kw(p, sc, pd.concat([prices, extra])))
    both = pd.concat([prices, extra])
    assert HO.non_sealed_dates(both.index, guard).equals(prices.index)


def test_alignment_errors_are_errors_not_fills(guard):
    p, sc, prices = small(guard)
    with pytest.raises(HO.HandoffError, match="exactly"):
        HO.run_engine(**kw(p, sc, prices[["A"]]))
    with pytest.raises(HO.HandoffError, match="not price dates"):
        HO.run_engine(**kw(p, sc, prices.iloc[1:]))


def test_pipeline_delay_plus_field_lag_raises(guard):
    p, sc, prices = small(guard, spec_lag=1)
    with pytest.raises(HO.HandoffError, match="twice"):
        HO.run_engine(**kw(p, sc, prices, execution_delay=1))
    HO.run_engine(**kw(p, sc, prices, execution_delay=0))


def test_quick_scorecard_passes_through_unchanged_and_needs_nonzero_cost(guard):
    p, sc, prices = small(guard)
    q = HO.run_quick(panel=p, scores=sc, prices=prices, execution_delay=0, positive_scores="centre", book_size=1000.0, cost_bps=10.0,
                     ann_factor=252, mode="pdf")
    assert q["label"] == "quick score, not verdict"
    m = q["metrics"]
    assert m["margin"] == pytest.approx(199 / 1000)  # same hand-computed numbers as evaluate.quick_test: net pnl [-1, 100, 100, 0]
    with pytest.raises(HO.HandoffError, match="non-zero"):
        HO.run_quick(panel=p, scores=sc, prices=prices, execution_delay=0, positive_scores="centre", book_size=1000.0, cost_bps=0.0,
                     ann_factor=252, mode="pdf")
    with pytest.raises(TypeError):
        HO.run_quick(panel=p, scores=sc, prices=prices, execution_delay=0, positive_scores="centre", book_size=1000.0, cost_bps=10.0, mode="pdf")


def test_pnl_deflation_uses_shared_k_and_is_labelled_separately():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    a, b = HO.pnl_deflation(r, 1), HO.pnl_deflation(r, 50)
    assert a["K"] == 1 and b["K"] == 50 and b["deflated_sharpe"] < a["deflated_sharpe"]
    assert "separate from the score-mode deflated score" in a["label"]
    assert HO.pnl_deflation(r, 0)["K"] == 1
