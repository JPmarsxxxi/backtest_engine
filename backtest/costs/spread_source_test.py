import os

import numpy as np
import pandas as pd
import pytest

from backtest.costs import spread_source as ss

T0 = 1609459200000          # 2021-01-01 00:00:00 UTC, ms
H = 3_600_000
DAY = 86_400_000


def _trades(rows):
    return pd.DataFrame(rows, columns=["t", "price", "qty", "taker_buy"])


def _ohlc(n=120, seed=0):
    r = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    mid = 100 * np.exp(np.cumsum(r.normal(0, 0.01, (n, 2)), axis=0))
    h = mid * (1 + r.uniform(0.001, 0.01, (n, 2)))
    lo = mid * (1 - r.uniform(0.001, 0.01, (n, 2)))
    c = lo + (h - lo) * r.uniform(0, 1, (n, 2))
    o = lo + (h - lo) * r.uniform(0, 1, (n, 2))
    f = lambda a: pd.DataFrame(a, index=idx, columns=["X", "Y"])
    return f(o), f(h), f(lo), f(c)


def _random_trades(seed, hours=4):
    r = np.random.default_rng(seed)
    n = 4000
    t = np.sort(T0 + r.integers(0, hours * H, n))
    mid = 100 + np.cumsum(r.normal(0, 0.01, n))
    buy = r.random(n) < 0.5
    price = np.round(np.where(buy, mid + 0.01, mid - 0.01), 2)
    return pd.DataFrame({"t": t, "price": price, "qty": r.uniform(0.1, 2, n), "taker_buy": buy})


# --- no-future: changing anything after t leaves every value at or before t unchanged ---

@pytest.mark.parametrize("method", ["corwin_schultz", "abdi_ranaldo", "roll", "edge"])
def test_estimators_do_not_read_the_future(method):
    if method == "edge":
        pytest.importorskip("bidask")
    o, h, lo, c = _ohlc()
    base = ss.estimate(h, lo, c, o, method=method, window=10)
    k = 60
    o2, h2, lo2, c2 = (x.copy() for x in (o, h, lo, c))
    for x in (o2, h2, lo2, c2):
        x.iloc[k + 1:] *= 1.5
    h2.iloc[k + 1:] *= 1.05
    lo2.iloc[k + 1:] *= 0.95
    pert = ss.estimate(h2, lo2, c2, o2, method=method, window=10)
    pd.testing.assert_frame_equal(base.iloc[:k + 1], pert.iloc[:k + 1])


def test_from_trades_and_resolve_do_not_read_the_future():
    tr = _random_trades(1)
    base = ss.from_trades(tr, tick=0.01)
    cut = T0 + 2 * H
    tr2 = tr.copy()
    late = tr2.t >= cut
    tr2.loc[late, "price"] += 0.5
    tr2.loc[late, "taker_buy"] = ~tr2.loc[late, "taker_buy"]
    pert = ss.from_trades(tr2, tick=0.01)
    upto = pd.Timestamp(cut, unit="ms")
    pd.testing.assert_frame_equal(base.loc[:upto], pert.loc[:upto])
    assert not base.loc[upto:].iloc[1:].equals(pert.loc[upto:].iloc[1:])      # the perturbation did bite later

    q = pd.DataFrame({"X": [1.0, np.nan, np.nan]}, index=base.index[:3])
    rb, _ = ss.resolve(quoted=q, trade_rebuilt=base[["half_bps"]].rename(columns={"half_bps": "X"}))
    rp, _ = ss.resolve(quoted=q, trade_rebuilt=pert[["half_bps"]].rename(columns={"half_bps": "X"}))
    pd.testing.assert_frame_equal(rb.loc[:upto], rp.loc[:upto])


# --- hand-worked case ---

def test_hand_worked_orders_and_bars():
    tr = _trades([
        (T0 + 1000, 100.00, 1.0, False),         # A sell: no earlier buy -> no cost
        (T0 + 2000, 100.02, 1.0, True),          # B buy, two fills in one ms = one order
        (T0 + 2000, 100.03, 1.0, True),
        (T0 + 3000, 100.02, 2.0, False),         # C sell at the last ask -> other side floored to 1 tick
        (T0 + 3000, 100.01, 1.0, True),          # D buy, same ms as C: C is not "earlier", so the guess is A
        (T0 + 4000, 99.99, 1.0, True),           # E buy below the last bid (wrong side) -> floored
        (T0 + 2 * H + 1000, 100.00, 1.0, False),  # F sell after an empty hour; tick is 0.1 by now
        (T0 + DAY + 1000, 100.00, 1.0, True),    # G next day: the guess resets, no earlier sell that day
    ])
    tick = pd.Series([0.01, 0.1], index=pd.to_datetime([T0, T0 + 2 * H], unit="ms"))
    o = ss.trade_orders(tr, tick)
    assert len(o) == 7
    half = {
        "B": (2 * abs(100.025 - 100.01) / 100.01 * 1e4) / 2,
        "C": (2 * abs(100.02 - 100.025) / 100.025 * 1e4) / 2,
        "D": (2 * abs(100.01 - 100.005) / 100.005 * 1e4) / 2,
        "E": (2 * abs(99.99 - 99.985) / 99.985 * 1e4) / 2,
        "F": (2 * abs(100.00 - 100.05) / 100.05 * 1e4) / 2,
    }
    exp = [np.nan, half["B"], half["C"], half["D"], half["E"], half["F"], np.nan]
    np.testing.assert_allclose(o.half_bps.to_numpy(), exp, rtol=1e-9)
    np.testing.assert_allclose(o.touch.to_numpy(), [100.00, 100.02, 100.02, 100.01, 99.99, 100.00, 100.00])
    np.testing.assert_allclose(o.vwap.to_numpy()[1], 100.025)

    b = ss.from_trades(tr, tick)
    end1 = pd.Timestamp(T0 + H, unit="ms")
    w = np.array([200.05, 200.04, 100.01, 99.99])
    v = np.array([half[k] for k in "BCDE"])
    assert b.loc[end1, "half_bps"] == pytest.approx((w * v).sum() / w.sum(), rel=1e-12)
    assert b.loc[end1, "orders"] == 4 and b.loc[end1, "notional"] == pytest.approx(w.sum())
    assert np.isnan(b.loc[pd.Timestamp(T0 + 2 * H, unit="ms"), "half_bps"])          # empty hour stays missing
    assert b.loc[pd.Timestamp(T0 + 2 * H, unit="ms"), "orders"] == 0
    assert b.loc[pd.Timestamp(T0 + 3 * H, unit="ms"), "half_bps"] == pytest.approx(half["F"])
    g_bar = pd.Timestamp(T0 + DAY + H, unit="ms")
    assert np.isnan(b.loc[g_bar, "half_bps"]) and b.loc[g_bar, "orders"] == 0       # G has no cost


def test_is_buyer_maker_input_is_the_inverse_of_taker_buy():
    tr = _random_trades(2, hours=1)
    bm = tr.drop(columns="taker_buy").assign(is_buyer_maker=~tr.taker_buy)
    pd.testing.assert_frame_equal(ss.from_trades(tr, 0.01), ss.from_trades(bm, 0.01))


def test_unsorted_or_missing_columns_raise():
    tr = _random_trades(3, hours=1)
    with pytest.raises(ValueError):
        ss.from_trades(tr.iloc[::-1], 0.01)
    with pytest.raises(ValueError):
        ss.from_trades(tr.drop(columns="taker_buy"), 0.01)
    with pytest.raises(ValueError):
        ss.from_trades(tr, pd.Series([0.01], index=pd.to_datetime([T0 + H], unit="ms")))   # no tick before first trade


# --- units ---

def test_units_match_from_bidask():
    rows = []
    for k in range(40):
        buy = k % 2 == 0
        rows.append((T0 + 1000 * (k + 1), 100.01 if buy else 99.99, 1.0, buy))
    b = ss.from_trades(_trades(rows), tick=0.01)
    exp = ss.from_bidask(pd.DataFrame({"X": [99.99]}), pd.DataFrame({"X": [100.01]})).iloc[0, 0]
    assert exp == pytest.approx(1.0)
    assert b.half_bps.dropna().iloc[0] == pytest.approx(exp, rel=1e-12)


# --- source order ---

def test_resolve_order_and_labels():
    idx = pd.date_range("2021-01-01", periods=4, freq="h")
    q = pd.DataFrame({"X": [1.0, np.nan, np.nan, np.nan], "Y": [np.nan] * 4}, index=idx)
    t = pd.DataFrame({"X": [9.0, 2.0, np.nan, np.nan], "Y": [3.0, np.nan, np.nan, np.nan]}, index=idx)
    half, lab = ss.resolve(quoted=q, trade_rebuilt=t)
    assert half.X.tolist()[:2] == [1.0, 2.0] and half.X.iloc[2:].isna().all()
    assert lab.X.tolist() == ["quoted", "trade_rebuilt", "missing", "missing"]
    assert lab.Y.tolist() == ["trade_rebuilt", "missing", "missing", "missing"]
    e = pd.DataFrame({"X": [5.0] * 4, "Y": [5.0] * 4}, index=idx)
    half2, lab2 = ss.resolve(quoted=q, trade_rebuilt=t, estimated=e)
    assert lab2.X.tolist() == ["quoted", "trade_rebuilt", "ohlc_estimate", "ohlc_estimate"]
    assert half2.X.iloc[2] == 5.0
    with pytest.raises(ValueError):
        ss.resolve()


def test_from_trades_panel_shapes():
    half, n = ss.from_trades_panel({"A": _random_trades(4, 2), "B": _random_trades(5, 3)}, {"A": 0.01, "B": 0.01})
    assert list(half.columns) == ["A", "B"] and half.shape == n.shape
    assert half.A.iloc[-1:].isna().all()                  # A has no trades in B's last hour


# --- the trial's numbers, on a real coin-day (reads D:; run with RUN_SLOW=1) ---

TRIAL = r"C:\Users\User\crypto-cost-trial"
PULL = r"D:\trading_data\binance_raw\pull_spot_daily_aggTrades_2021-2023\raw"


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="reads D:; set RUN_SLOW=1")
def test_matches_the_trial_on_adausdt_2021_06_01():
    import gzip, hashlib, io, sys, zipfile
    sys.path.insert(0, r"C:\Users\User\trading-data")
    from trading_data import safe_io as sio
    sym, day = "ADAUSDT", "2021-06-01"
    u = os.path.join(PULL, f"{sym}_{day}")
    z = gzip.decompress(sio.read_bytes(os.path.join(u, "p00000.bin.gz")))
    c = gzip.decompress(sio.read_bytes(os.path.join(u, "p00001.bin.gz"))).decode().split()[0]
    assert hashlib.sha256(z).hexdigest() == c
    zf = zipfile.ZipFile(io.BytesIO(z)); raw = zf.read(zf.namelist()[0])
    names = ["agg_id", "price", "qty", "first_id", "last_id", "t", "is_buyer_maker", "best"]
    tr = pd.read_csv(io.BytesIO(raw), header=0 if raw[:1].isalpha() else None, names=names,
                     usecols=["price", "qty", "t", "is_buyer_maker"])
    tr["is_buyer_maker"] = tr.is_buyer_maker.astype(str).str.lower().eq("true")
    fd = pd.read_csv(os.path.join(TRIAL, "out", "fresh_days.csv"))
    tick = float(fd[(fd.coin == sym) & (fd.day == day)].tick.iloc[0])

    o = ss.trade_orders(tr, tick)
    Z = pd.read_parquet(os.path.join(TRIAL, "out", "other_side_orders_fresh.parquet"))
    Z = Z[(Z.coin == sym) & (Z.day == day)]
    mid = np.where(Z.buy, Z.touch * (1 - Z.g_floor / 2e4), Z.touch * (1 + Z.g_floor / 2e4))
    Z = Z.assign(trial_half=np.abs(Z.vwap - mid) / mid * 1e4)          # step 9 add_costs(RAW_FLOOR) / 2
    # vwap is summed in a different order than the trial's bincount, so it differs in the last float digits
    key = ["t", "buy", "touch", "vr"]
    o, Z = o.assign(vr=o.vwap.round(9)), Z.assign(vr=Z.vwap.round(9))
    # same-side orders split by an opposite order inside one ms share a key; their guess (strictly earlier) is the same
    rng_ = o.groupby(key).half_bps.agg(lambda x: x.max() - x.min())
    assert (rng_.fillna(0) < 1e-6).all()
    o = o.drop_duplicates(key).drop(columns="vwap")
    m = Z.merge(o, on=key, how="left", validate="many_to_one")
    assert len(m) == len(Z) > 10_000 and m.half_bps.notna().all()
    assert np.abs(m.half_bps - m.trial_half).max() < 1e-6
    hm = m.groupby("hour").apply(lambda h: pd.Series({
        "eng": np.average(h.half_bps, weights=h.w), "trial": np.average(h.trial_half, weights=h.w)}))
    assert np.abs(hm.eng - hm.trial).max() < 1e-6
