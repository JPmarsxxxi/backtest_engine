"""Stage 6: the realism and usefulness report (acceptance 13, 14)."""
from __future__ import annotations

import re

import numpy as np
import pytest

from mc_standard import CheckFailure, RealismStat, abs_return_autocorr
from mc_generators.gaussian import Gbm
from mc_generators.garch import Garch
from mc_generators.report import build_report, render, save_report

from .helpers import business_dates, garch_series


def _tail_ratio(x):
    a = np.abs(x - x.mean())
    return float(np.quantile(a, 0.99) / np.quantile(a, 0.5))


def _drawdown(path):
    level = np.concatenate([[0.0], np.cumsum(path.mean(axis=1))])
    return float(np.max(np.maximum.accumulate(level) - level))


@pytest.fixture(scope="module")
def made_up():
    rng = np.random.default_rng(11)
    t_series = rng.standard_t(3, 4000) * 0.01  # Fat-tailed made-up returns.
    dates = business_dates(4000)
    fitted = Gbm(parameter_uncertainty="fixed", singular_covariance="refuse").fit(
        t_series[:2000], weights=None, dates=dates[:2000], learning_window=[dates[0], dates[1999]], sealed_dates=[])
    held = [(t_series[s:s + 250], dates[s:s + 250]) for s in range(2000, 4000, 250)]
    report = build_report(
        fitted, real=t_series[:2000], dates=dates[:2000], sealed_dates=[],
        statistics=[RealismStat("tail_ratio_q99_q50", _tail_ratio, False), abs_return_autocorr(1)],
        to_series=lambda p: p[:, 0], stretch_length=250, n_paths=300, master_seed=5, workers=1,
        risk_statistics={"tail_ratio_q99_q50": "higher_is_riskier"}, fourth_moment_statistics=[],
        strategy_statistic=_drawdown,
        strategy_name="maximum drawdown", strategy_risk="higher_is_riskier", held_out=held)
    return fitted, report, dates


def test_report_has_the_side_by_side_table_wobble_and_strategy_part(made_up):
    _, report, _ = made_up
    row = report["statistics"][0]
    assert row["real"] is not None and isinstance(row["real_stretch_wobble"], dict)
    assert "p05" in row["generated"] and "p95" in row["generated"]
    assert len(report["strategy"]["held_out"]) == 8


def test_normal_innovations_on_a_t_series_are_flagged_as_understating_risk(made_up):
    _, report, _ = made_up
    assert any("tail_ratio_q99_q50" in f and "makes risk look smaller" in f for f in report["flags"])


def test_report_has_no_verdict_wording(made_up, tmp_path):
    _, report, _ = made_up
    text = render(report)
    assert not re.search(r"\b(pass|passes|passed|fail|fails|failed)\b", text, re.I)
    assert save_report(report, tmp_path).exists()


def test_held_out_stretch_inside_learning_window_is_refused(made_up):
    fitted, _, dates = made_up
    series = np.random.default_rng(1).standard_normal(2000) * 0.01
    with pytest.raises(CheckFailure) as caught:
        build_report(fitted, real=series, dates=dates[:2000], sealed_dates=[], statistics=[abs_return_autocorr(1)],
                     to_series=lambda p: p[:, 0], stretch_length=250, n_paths=30, master_seed=5, workers=1,
                     risk_statistics={}, fourth_moment_statistics=[], strategy_statistic=_drawdown,
                     strategy_name="dd",
                     strategy_risk="higher_is_riskier", held_out=[(series[:250], dates[:250])])
    assert caught.value.rule_id == "B3"


def test_sealed_real_dates_are_refused(made_up):
    fitted, _, dates = made_up
    series = np.zeros(2000)
    with pytest.raises(CheckFailure) as caught:
        build_report(fitted, real=series, dates=dates[:2000], sealed_dates=[dates[10]], statistics=[],
                     to_series=lambda p: p[:, 0], stretch_length=250, n_paths=30, master_seed=5, workers=1,
                     risk_statistics={}, fourth_moment_statistics=[])
    assert caught.value.rule_id == "Q6"


def _kurtosis(x):
    z = x - x.mean()
    return float(np.mean(z**4) / np.mean(z**2) ** 2)


def test_garch_without_a_finite_fourth_moment_marks_fourth_moment_statistics_unreliable():
    """SPEC section 6 (V1): allowed, the card says so, and the report marks the statistics the user names."""
    y = garch_series(np.random.default_rng(0), 3000, omega=0.05, alpha=0.25, beta=0.70)[:, 0]
    dates = business_dates(3000)
    fitted = Garch(mean="constant", asymmetry="off", innovation="normal", nu_rule=None, nu=None,
                   start="unconditional", burn_in=500, parameter_uncertainty="fixed").fit(
        y, weights=None, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[])
    assert fitted.fit_record["assets"][0]["fourth_moment_finite"] is False
    report = build_report(fitted, real=y, dates=dates, sealed_dates=[],
                          statistics=[RealismStat("kurtosis", _kurtosis, False), abs_return_autocorr(1)],
                          to_series=lambda p: p[:, 0], stretch_length=250, n_paths=60, master_seed=2, workers=1,
                          risk_statistics={}, fourth_moment_statistics=["kurtosis"])
    rows = {r["statistic"]: r for r in report["statistics"]}
    assert rows["kurtosis"]["unreliable"] and rows[abs_return_autocorr(1).name]["unreliable"] is None
    assert any("kurtosis: unreliable" in f for f in report["flags"])
    text = render(report)
    assert "kurtosis (unreliable: no finite fourth moment)" in text and "Fourth moment infinite" in text


def test_fourth_moment_statistics_must_be_stated_and_named(made_up):
    fitted, _, dates = made_up
    series = np.random.default_rng(2).standard_normal(2000) * 0.01
    common = dict(real=series, dates=dates[:2000], sealed_dates=[], statistics=[abs_return_autocorr(1)],
                  to_series=lambda p: p[:, 0], stretch_length=250, n_paths=30, master_seed=5, workers=1,
                  risk_statistics={})
    with pytest.raises(CheckFailure) as caught:
        build_report(fitted, fourth_moment_statistics=None, **common)
    assert caught.value.rule_id == "Q7"
    with pytest.raises(CheckFailure) as caught:
        build_report(fitted, fourth_moment_statistics=["kurtosis"], **common)
    assert caught.value.rule_id == "A1"
