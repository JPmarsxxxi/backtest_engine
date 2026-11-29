"""Swap.at_rollover: charged at the venue's rollover instant, MT5 triple day and weekend, points / interest / bps
modes (SPEC_ENGINE B4). The per-bar Swap(...) is unchanged (costs_test.py)."""
import numpy as np
import pandas as pd
import pytest

from backtest.costs import Swap
from backtest.data import DataPanel

NY = "America/New_York"


def _panel(idx, price=100.0, cols=("X",)):
    return DataPanel(pd.DataFrame(price, index=idx, columns=list(cols)), check_outliers=False)


def _charges(sw, panel, pos):
    return pd.Series([sw.holding_cost(pos, panel.as_of(t)) for t in panel.dates], index=panel.dates)


def _old_multiplier(grid_utc, triple_day_mt5, rollover_ny_hour):
    """The routine's old lib/venue.rollover_multiplier, kept here as the reference it replaces."""
    ny = pd.DatetimeIndex(grid_utc).tz_localize("UTC").tz_convert(NY)
    at = (ny.hour == int(rollover_ny_hour)) & (ny.minute == 0)
    triple_py = (int(triple_day_mt5) - 1) % 7
    mult = np.select([ny.weekday == triple_py, ny.weekday >= 5], [3.0, 0.0], 1.0)
    return pd.Series(np.where(at, mult, 0.0), index=pd.DatetimeIndex(grid_utc))


TERMS = {"mode": 5, "long": -36.5, "short": -36.5, "hour": 17, "triple_day": 3}       # 0.1% a night, x3 Wednesday


def test_triple_day_charges_three_nights_and_other_bars_none():
    idx = pd.date_range("2024-01-01", "2024-01-14 23:00", freq="h")               # UTC bar ends, two weeks
    p = _panel(idx)
    ch = _charges(Swap.at_rollover({"X": TERMS}), p, pd.Series({"X": 10_000.0}))
    night = 10_000 * 36.5 / 100 / 365
    ny = idx.tz_localize("UTC").tz_convert(NY)
    roll = (ny.hour == 17) & (ny.minute == 0)
    assert (ch[~roll] == 0).all()                                                   # no rollover crossed: 0
    wed = roll & (ny.weekday == 2)
    assert np.allclose(ch[wed], 3 * night)                                          # triple day: 3 nights
    assert (ch[roll & (ny.weekday >= 5)] == 0).all()                                # weekend: 0
    assert np.allclose(ch[roll & (ny.weekday.isin([0, 1, 3, 4]))], night)


def test_same_numbers_as_the_routine_rule_it_replaces_across_dst():
    idx = pd.date_range("2023-03-01", "2023-11-30", freq="h")                     # both DST switches
    p = _panel(idx, price=1.10)
    pos = pd.Series({"X": -25_000.0})
    for terms in (dict(TERMS, triple_day=5), {"mode": 1, "long": -10.88, "short": 4.2, "point": 1e-5, "hour": 17,
                                               "triple_day": 3}):
        ch = _charges(Swap.at_rollover({"X": terms}), p, pos)
        m = _old_multiplier(idx, terms["triple_day"], 17)
        raw = terms["short"]
        f = raw * terms["point"] / 1.10 if terms["mode"] == 1 else raw / 100 / 365
        want = -f * 25_000 * m
        want.iloc[0] = 0.0                                                          # first bar: no previous bar
        assert np.allclose(ch.values, want.values, rtol=0, atol=1e-12)


def test_a_bar_spanning_the_rollover_is_charged_once_and_a_gap_counts_each_night():
    idx = pd.DatetimeIndex(["2024-01-08 20:00", "2024-01-09 04:00",                 # 4h bars: crosses Mon 17:00 NY
                            "2024-01-09 08:00", "2024-01-12 08:00"])               # gap over Tue, Wed(x3), Thu
    p = _panel(idx)
    ch = _charges(Swap.at_rollover({"X": TERMS}), p, pd.Series({"X": 10_000.0}))
    night = 10_000 * 36.5 / 100 / 365
    assert np.allclose(ch.values, [0.0, 1 * night, 0.0, 5 * night])


def test_points_mode_uses_the_bar_price_and_side():
    idx = pd.date_range("2024-01-08 21:00", periods=3, freq="h")                    # 22:00 UTC = 17:00 NY (Monday)
    prices = pd.DataFrame({"X": [1.0, 2.0, 2.0]}, index=idx)
    p = DataPanel(prices, check_outliers=False)
    sw = Swap.at_rollover({"X": {"mode": "points", "long": -10.0, "short": 3.0, "point": 1e-4, "hour": 17,
                                 "triple_day": 3}})
    assert sw.holding_cost(pd.Series({"X": 1_000.0}), p.as_of(idx[1])) == pytest.approx(10 * 1e-4 / 2.0 * 1_000)
    assert sw.holding_cost(pd.Series({"X": -1_000.0}), p.as_of(idx[1])) == pytest.approx(-3 * 1e-4 / 2.0 * 1_000)
    assert sw.holding_cost(pd.Series({"X": 1_000.0}), p.as_of(idx[2])) == 0.0


def test_utc_day_change_and_seasonal_hour_conventions():
    """The replication conventions: first bar of a new UTC day x3 on Saturday (x100); 21:00 UTC, 22:00 between
    12-08 and 03-08, x3 Friday, weekends charged (x045)."""
    idx = pd.date_range("2021-11-01", "2022-04-01", freq="h")
    p = _panel(idx)
    pos = pd.Series({"X": 5_000.0})
    a = _charges(Swap.at_rollover({"X": {"mode": "bps", "long": -8.22, "short": -8.22, "hour": 0, "tz": "UTC",
                                         "triple_day": 6, "weekend_days": []}}), p, pos)
    nd = np.r_[False, idx.normalize()[1:] != idx.normalize()[:-1]]
    want = pd.Series(np.where(nd, np.where(idx.dayofweek == 5, 3.0, 1.0), 0.0), index=idx) * 5_000 * 8.22 / 1e4
    assert np.allclose(a.values, want.values)
    b = _charges(Swap.at_rollover({"X": {"mode": "bps", "long": -8.22, "short": -8.22, "tz": "UTC",
                                         "hour": {"default": 21, "seasons": [["12-08", "03-08", 22]]},
                                         "triple_day": 5, "weekend_days": []}}), p, pos)
    md = idx.strftime("%m-%d")
    hr = np.where((md >= "12-08") | (md <= "03-08"), 22, 21)
    at = (idx.hour == hr) & (idx.minute == 0)
    want = pd.Series(np.where(at, np.where(idx.dayofweek == 4, 3.0, 1.0), 0.0), index=idx) * 5_000 * 8.22 / 1e4
    want.iloc[0] = 0.0
    assert np.allclose(b.values, want.values)


def test_flat_and_unlisted_assets_pay_nothing_and_terms_have_no_defaults():
    idx = pd.date_range("2024-01-08 21:00", periods=3, freq="h")
    p = _panel(idx, cols=("X", "Y"))
    sw = Swap.at_rollover({"X": TERMS})
    assert sw.holding_cost(pd.Series({"X": 0.0, "Y": 9_999.0}), p.as_of(idx[1])) == 0.0
    for k in ("mode", "long", "short", "hour", "triple_day"):
        with pytest.raises(ValueError, match=k):
            Swap.at_rollover({"X": {kk: v for kk, v in TERMS.items() if kk != k}})
    with pytest.raises(ValueError, match="point"):
        Swap.at_rollover({"X": dict(TERMS, mode=1)})
    with pytest.raises(ValueError, match="mode"):
        Swap.at_rollover({"X": dict(TERMS, mode=7)})
    with pytest.raises(NotImplementedError):
        sw.rate_vectors(pd.Index(["X"]))
