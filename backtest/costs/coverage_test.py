import warnings

import numpy as np
import pandas as pd
import pytest

from backtest.costs import RealizedSpread
from backtest.costs.coverage import CostCoverage
from backtest.data import DataPanel
from backtest.engine import Engine
from backtest.risk import RiskConfig
from backtest.strategy import Strategy

IDX = pd.date_range("2024-01-01", periods=5, freq="B")


@pytest.fixture
def panel():
    prices = pd.DataFrame({"A": [100.0] * 5, "B": [100.0] * 5}, index=IDX)
    return DataPanel(prices)


class _ByDay(Strategy):
    rebalance_frequency = "daily"
    risk = RiskConfig(max_position=1.0, max_gross=2.0, max_net=2.0)

    def __init__(self, plan):
        self.plan = plan            # list of {asset: weight}, one per bar

    def generate_weights(self, data, t):
        return pd.Series(self.plan[IDX.get_loc(t)])


def _half(a, b):
    return pd.DataFrame({"A": a, "B": b}, index=IDX, dtype=float)


def test_complete_costs_change_nothing(panel):
    s = _ByDay([{"A": 0.5, "B": 0.5}] * 5)
    h = _half([2.0] * 5, [2.0] * 5)
    base = Engine(panel, s, costs=RealizedSpread(half_bps=h)).run()
    cov = Engine(panel, s, costs=RealizedSpread(half_bps=h), coverage=CostCoverage(h, verbose=False)).run()
    pd.testing.assert_series_equal(base.equity_curve, cov.equity_curve)
    assert base.skipped is None and (cov.skipped == 0).all().all()
    assert cov.metadata["cost_coverage"]["trades_skipped"] == 0


def test_missing_cost_skips_the_trade_and_charges_nothing(panel):
    s = _ByDay([{"A": 0.5, "B": 0.5}] * 5)
    h = _half([2.0] * 5, [np.nan] * 5)            # B never has a cost
    with pytest.warns(UserWarning, match="FETCH DATA"):
        r = Engine(panel, s, costs=RealizedSpread(half_bps=h), coverage=CostCoverage(h, verbose=False)).run()
    assert (r.positions.B == 0).all() and (r.trades.B == 0).all()
    assert r.skipped.B.iloc[0] == pytest.approx(500_000.0)
    assert r.costs.iloc[0] == pytest.approx(500_000.0 * 2.0 / 1e4)     # only A's trade is charged
    rep = r.metadata["cost_coverage"]
    assert rep["per_asset"]["B"]["skipped"] == 5 and rep["fetch_needed"]
    assert rep["missing_runs"] == [{"asset": "B", "start": IDX[0], "end": IDX[-1], "bars": 5}]


def test_exits_are_skipped_too_and_the_position_is_reported_stuck(panel):
    plan = [{"A": 1.0}, {"A": 1.0}, {"A": 0.0}, {"A": 0.0}, {"A": 0.0}]
    h = _half([1.0, 1.0, np.nan, np.nan, 1.0], [1.0] * 5)
    with pytest.warns(UserWarning):
        r = Engine(panel, _ByDay(plan), coverage=CostCoverage(h, verbose=False)).run()
    assert r.positions.A.tolist() == pytest.approx([1e6, 1e6, 1e6, 1e6, 0.0])   # exit waits for the cost
    a = r.metadata["cost_coverage"]["per_asset"]["A"]
    assert a["skipped"] == 2 and a["stuck_bars"] == 2 and a["longest_stuck"] == 2


def test_point_in_time_read_and_unknown_asset(panel):
    s = _ByDay([{"A": 0.5, "B": 0.5}] * 5)
    hourly = pd.DataFrame({"A": [3.0, np.nan]}, index=[IDX[0] - pd.Timedelta("1h"), IDX[2] - pd.Timedelta("1h")])
    cov = CostCoverage(hourly, verbose=False)
    ok = cov.available(IDX, ["A", "B"])
    assert ok[:, 0].tolist() == [True, True, False, False, False]     # last row <= t, NaN stays NaN
    assert not ok[:, 1].any()                                         # no column -> no cost
    with pytest.warns(UserWarning):
        Engine(panel, s, coverage=cov).run()


def test_thresholds_and_fetch_hint(panel):
    plan = [{"A": 0.5, "B": 0.5}, {"A": 0.6, "B": 0.4}, {"A": 0.5, "B": 0.5}, {"A": 0.6, "B": 0.4},
            {"A": 0.5, "B": 0.5}]
    h = _half([1.0] * 5, [1.0, 1.0, 1.0, 1.0, np.nan])     # 1 of B's 5 trades skipped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = Engine(panel, _ByDay(plan), coverage=CostCoverage(h, warn_trades=0.5, warn_notional=0.5,
                                                              warn_asset=0.5, verbose=False)).run()
    assert not r.metadata["cost_coverage"]["fetch_needed"]
    hint = lambda a, s_, e: f"{a} {s_:%Y-%m-%d}..{e:%Y-%m-%d}"
    with pytest.warns(UserWarning, match="FETCH DATA"):
        r = Engine(panel, _ByDay(plan), coverage=CostCoverage(h, fetch_hint=hint, verbose=False)).run()
    rep = r.metadata["cost_coverage"]
    assert rep["assets_over_threshold"] == ["B"] and rep["skip_share_trades"] == pytest.approx(0.1)
    assert rep["missing_runs"][0]["fetch"] == "B 2024-01-05..2024-01-05"


def test_report_is_printed(panel, capsys):
    h = _half([1.0] * 5, [1.0] * 5)
    Engine(panel, _ByDay([{"A": 0.5}] * 5), coverage=CostCoverage(h)).run()
    assert "COST COVERAGE: skipped 0 of 1 trades" in capsys.readouterr().out
