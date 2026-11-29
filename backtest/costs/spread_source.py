"""Spread source layer -- produce a per-bar half-spread (bps) frame to feed RealizedSpread.

All functions return HALF-spread in basis points (same convention as Spread(half_bps=...) and
RealizedSpread). The order to use them in (user decision 2026-11-15, crypto cost trial):

  1. from_bidask(bid, ask)        MEASURED: real quotes. Always first.
  2. from_trades(trades, tick)    TRADE-REBUILT: no quotes, but trade prints with the taker side
                                  (e.g. Binance aggTrades is_buyer_maker). Rule in trade_orders().
  3. neither                      MISSING: NaN, labelled. Never filled, never a silent OHLC fallback
                                  (data-hygiene rule 9). resolve() applies this order.

  estimate(OHLC, method=...)      OHLC estimators (EDGE, Abdi-Ranaldo, Corwin-Schultz, Roll). Opt-in by
                                  name only. They get the level wrong on crypto: on Binance spot 2020-21
                                  EDGE was ~3x too high for BTC/ETH with hourly correlation 0.3-0.65, and
                                  CS/AR were worse (C:/Users/User/crypto-cost-trial/TRIAL.md, 2.4). A
                                  daily-bar test on US stocks failed every cell too.

Trade-rebuilt accuracy (TRIAL.md 2.4, fresh 2021-23 Binance spot days vs real quotes): smaller coins
0.97-1.06x on average, 90% of hours within 0.74-1.36x, typical miss 0.3-0.8 bp; BTC/ETH 0.85x. The error
grows in volatile hours (test T5 failed), so use a high percentile as the buffer. Validated on Binance
spot only: other venues, perps and order sizes beyond those that traded are untested.
"""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

_BPS = 10_000.0
_METHODS = ("edge", "abdi_ranaldo", "corwin_schultz", "roll")
_CONST = 3.0 - 2.0 * np.sqrt(2.0)  # Corwin-Schultz constant


def from_bidask(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """MEASURED half-spread (bps) from real bid/ask. half_bp = (ask-bid)/mid * 1e4 / 2."""
    mid = (ask + bid) / 2.0
    return (ask - bid).div(mid).mul(_BPS / 2.0)


def _corwin_schultz(high: pd.DataFrame, low: pd.DataFrame, window: int) -> pd.DataFrame:
    # the pair (t-1, t): a value at t never reads bar t+1
    hi_t, hi_t1 = high.shift(1), high
    lo_t, lo_t1 = low.shift(1), low
    himax = np.maximum(hi_t, hi_t1)
    lomin = np.minimum(lo_t, lo_t1)
    beta = np.log(hi_t / lo_t) ** 2 + np.log(hi_t1 / lo_t1) ** 2
    gamma = np.log(himax / lomin) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _CONST - np.sqrt(gamma / _CONST)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))  # proportional full spread
    s = s.clip(lower=0.0)
    return s.rolling(window, min_periods=max(2, window // 2)).mean()


def _abdi_ranaldo(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int) -> pd.DataFrame:
    eta = (np.log(high) + np.log(low)) / 2.0           # log mid-range
    c = np.log(close)
    x = 4.0 * (c.shift(1) - eta.shift(1)) * (c.shift(1) - eta)   # pair (t-1, t): never reads bar t+1
    s2 = x.rolling(window, min_periods=max(2, window // 2)).mean().clip(lower=0.0)
    return np.sqrt(s2)                                  # proportional full spread


def _roll(close: pd.DataFrame, window: int) -> pd.DataFrame:
    dp = np.log(close).diff()
    x, y = dp, dp.shift(1)
    cov = (x * y).rolling(window, min_periods=max(2, window // 2)).mean() \
        - x.rolling(window, min_periods=max(2, window // 2)).mean() \
        * y.rolling(window, min_periods=max(2, window // 2)).mean()
    return 2.0 * np.sqrt((-cov).clip(lower=0.0))        # proportional full spread


def _edge(open_, high, low, close, window):
    try:
        from bidask import edge_rolling
    except ImportError as e:  # pragma: no cover
        raise ImportError("method='edge' requires the bidask package: pip install bidask") from e
    out = {}
    for col in close.columns:
        df = pd.DataFrame({"open": open_[col], "high": high[col],
                           "low": low[col], "close": close[col]})
        out[col] = edge_rolling(df, window=window)      # proportional full spread series
    return pd.DataFrame(out).reindex(index=close.index, columns=close.columns).clip(lower=0.0)


def estimate(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    open_: Optional[pd.DataFrame] = None,
    method: str = "abdi_ranaldo",
    window: int = 21,
) -> pd.DataFrame:
    """ESTIMATED rolling half-spread (bps) from OHLC. Returns date x asset.

    method: 'edge' (needs bidask) | 'abdi_ranaldo' | 'corwin_schultz' | 'roll'. window: rolling bars (>= 2).
    Each value at t uses bars <= t only (CS and AR read bar t+1 until 2026-11-15).
    Opt-in only: wrong on crypto (module docstring); prefer from_bidask, then from_trades.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if method == "edge":
        if open_ is None:
            raise ValueError("method='edge' requires open_ (OHLC).")
        s = _edge(open_, high, low, close, window)
    elif method == "abdi_ranaldo":
        s = _abdi_ranaldo(high, low, close, window)
    elif method == "corwin_schultz":
        s = _corwin_schultz(high, low, window)
    else:
        s = _roll(close, window)
    return s.mul(_BPS / 2.0)  # proportional full spread -> HALF-spread in bps


_TRADE_COLS = ("t", "price", "qty")


def _tick_per_order(tick, t_ms: np.ndarray) -> np.ndarray:
    if np.isscalar(tick):
        return np.full(len(t_ms), float(tick))
    tk = pd.Series(tick).sort_index()
    idx = tk.index
    at = (idx.asi8 // 1_000_000) if isinstance(idx, pd.DatetimeIndex) else np.asarray(idx, dtype=np.int64)
    i = np.searchsorted(at, t_ms, side="right") - 1
    if (i < 0).any():
        raise ValueError("tick series starts after the first trade")
    return tk.to_numpy(float)[i]


def trade_orders(trades: pd.DataFrame, tick) -> pd.DataFrame:
    """Per taker order: own touch, rebuilt other side, and the effective HALF-spread (bps).

    trades: one instrument, time-ordered, columns t (ms since epoch, UTC), price, qty, and either
    taker_buy (bool) or Binance's is_buyer_maker (True = the seller was the taker).
    tick: tick size, a scalar or a Series indexed by time (in force from that time on).

    Rule (crypto cost trial, method FLOOR; change it only by re-running the trial):
      order       = consecutive prints with the same ms and the same taker side; touch = best price
                    (min for buys, max for sells), vwap and notional over its prints;
      own side    = the touch (a buy shows the ask, a sell the bid);
      other side  = touch of the latest STRICTLY EARLIER opposite-side order the same UTC day, put at
                    exactly 1 tick from the touch when closer than that or on the wrong side;
                    none that day -> NaN;
      half_bps    = |vwap - mid| / mid * 1e4, mid = (own + other) / 2.
    """
    miss = [c for c in _TRADE_COLS if c not in trades]
    if miss or not ({"taker_buy", "is_buyer_maker"} & set(trades.columns)):
        raise ValueError(f"trades need t, price, qty and taker_buy or is_buyer_maker (missing {miss or 'side'})")
    t = trades["t"].to_numpy(np.int64)
    if len(t) and (np.diff(t) < 0).any():
        raise ValueError("trades must be sorted by time")
    side = (trades["taker_buy"].to_numpy(bool) if "taker_buy" in trades
            else ~trades["is_buyer_maker"].to_numpy(bool))
    p = trades["price"].to_numpy(float)
    q = trades["qty"].to_numpy(float)

    start = np.flatnonzero(np.r_[True, (t[1:] != t[:-1]) | (side[1:] != side[:-1])])
    ot, buy = t[start], side[start]
    notional = np.add.reduceat(p * q, start)
    vwap = notional / np.add.reduceat(q, start)
    touch = np.where(buy, np.minimum.reduceat(p, start), np.maximum.reduceat(p, start))

    day = ot // 86_400_000
    guess = np.full(len(ot), np.nan)
    for mine in (buy, ~buy):
        theirs = ~mine
        if not theirs.any():
            continue
        tt, tp, td = ot[theirs], touch[theirs], day[theirs]
        i = np.searchsorted(tt, ot[mine], side="left") - 1          # strictly earlier
        ii = np.clip(i, 0, None)
        ok = (i >= 0) & (td[ii] == day[mine])
        guess[mine] = np.where(ok, tp[ii], np.nan)

    tick_bp = _tick_per_order(tick, ot) / touch * 1e4
    g = np.where(buy, touch - guess, guess - touch) / touch * 1e4
    g = np.maximum(g, tick_bp)                                      # NaN stays NaN
    mid = np.where(buy, touch * (1 - g / 2e4), touch * (1 + g / 2e4))
    return pd.DataFrame({"t": ot, "buy": buy, "touch": touch, "vwap": vwap, "notional": notional,
                         "other": np.where(buy, touch * (1 - g / 1e4), touch * (1 + g / 1e4)),
                         "half_bps": np.abs(vwap - mid) / mid * 1e4})


def from_trades(trades: pd.DataFrame, tick, bar: str = "1h") -> pd.DataFrame:
    """TRADE-REBUILT half-spread (bps) per bar for one instrument (rule: trade_orders).

    Returns columns half_bps (notional-weighted mean over the bar's priced orders), orders (priced
    orders) and notional. Bars are labelled by their END (UTC, tz-naive) and cover [end - bar, end),
    so a value at t uses only trades before t (point-in-time for RealizedSpread). A bar with no priced
    order has half_bps NaN and orders 0. Nothing is filled.
    """
    if not len(trades):
        return pd.DataFrame({"half_bps": [], "orders": [], "notional": []}, index=pd.DatetimeIndex([]))
    o = trade_orders(trades, tick)
    o = o[np.isfinite(o.half_bps.to_numpy())]
    t_all = pd.to_datetime(trades["t"].to_numpy(np.int64), unit="ms")
    step = pd.Timedelta(bar)
    idx = pd.date_range(t_all.min().floor(bar) + step, t_all.max().floor(bar) + step, freq=bar)
    key = pd.to_datetime(o.t.to_numpy(np.int64), unit="ms").floor(bar) + step
    w = o.notional.to_numpy()
    g = pd.DataFrame({"wh": o.half_bps.to_numpy() * w, "w": w, "n": 1}, index=key).groupby(level=0).sum()
    g = g.reindex(idx)
    return pd.DataFrame({"half_bps": g.wh / g.w, "orders": g.n.fillna(0).astype(int),
                         "notional": g.w.fillna(0.0)}, index=idx)


def from_trades_panel(trades: Mapping[str, pd.DataFrame], tick, bar: str = "1h"):
    """from_trades for several assets -> (half_bps, orders), date x asset frames on the union of bars.

    tick: one scalar for all assets, or a mapping asset -> scalar or Series.
    """
    res = {a: from_trades(tr, tick[a] if isinstance(tick, Mapping) else tick, bar) for a, tr in trades.items()}
    half = pd.DataFrame({a: r.half_bps for a, r in res.items()})
    n = pd.DataFrame({a: r.orders for a, r in res.items()}).reindex(half.index).fillna(0).astype(int)
    return half, n


def resolve(quoted: Optional[pd.DataFrame] = None, trade_rebuilt: Optional[pd.DataFrame] = None,
            estimated: Optional[pd.DataFrame] = None):
    """Apply the source order per cell -> (half_bps, label), date x asset on the union of all inputs.

    quoted (from_bidask) wins wherever it is not NaN, then trade_rebuilt (from_trades_panel). A cell
    with neither is NaN and labelled "missing". An OHLC estimate is used only if passed as `estimated`
    (label "ohlc_estimate"), never by default.
    NOTE: RealizedSpread charges NaN as 0 (fillna(0)), so decide what to do with "missing" cells
    before feeding it, e.g. don't trade them, or charge an explicit conservative constant.
    """
    frames = [(k, f) for k, f in (("quoted", quoted), ("trade_rebuilt", trade_rebuilt),
                                  ("ohlc_estimate", estimated)) if f is not None]
    if not frames:
        raise ValueError("resolve needs at least one source frame")
    idx, cols = frames[0][1].index, frames[0][1].columns
    for _, f in frames[1:]:
        idx, cols = idx.union(f.index), cols.union(f.columns, sort=False)
    half = pd.DataFrame(np.nan, index=idx, columns=cols)
    label = pd.DataFrame("missing", index=idx, columns=cols)
    for k, f in frames:
        take = half.isna() & f.reindex(index=idx, columns=cols).notna()
        half = half.mask(take, f.reindex(index=idx, columns=cols))
        label = label.mask(take, k)
    return half, label


def quick_test() -> None:
    """Synthetic: exact recovery from bid/ask; order-of-magnitude recovery from OHLC."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=400, freq="B")
    cols = ["X", "Y"]

    # --- from_bidask: exact ---
    mid = pd.DataFrame(100.0, index=dates, columns=cols)
    half_frac = 0.0005  # 5 bps half-spread
    ask = mid * (1 + half_frac)
    bid = mid * (1 - half_frac)
    hb = from_bidask(bid, ask)
    assert np.allclose(hb.values, 5.0, atol=1e-6)  # 5 bps everywhere

    # --- estimators: monotonic in the true spread, non-negative, plausible units ---
    # Clean microstructure sim: high/low = mid +/- half-spread (range ~ the spread),
    # close/open bounce +/- half-spread around a low-vol random-walk mid.
    def _ohlc(h, seed):
        r = np.random.default_rng(seed)
        n = 500
        dts = pd.date_range("2020-01-01", periods=n, freq="B")
        lm = np.log(100.0) + np.cumsum(r.normal(0, 0.003, (n, 2)), axis=0)
        mm = pd.DataFrame(np.exp(lm), index=dts, columns=cols)
        sgn = pd.DataFrame(r.choice([-1.0, 1.0], (n, 2)), index=dts, columns=cols)
        sgn2 = pd.DataFrame(r.choice([-1.0, 1.0], (n, 2)), index=dts, columns=cols)
        return mm * (1 + h), mm * (1 - h), mm * (1 + h * sgn), mm * (1 + h * sgn2)

    small = _ohlc(0.0005, 1)   # 5 bp half-spread
    large = _ohlc(0.0050, 2)   # 50 bp half-spread
    for method in ("abdi_ranaldo", "corwin_schultz", "roll"):
        med_s = estimate(*small, method=method, window=60).stack().median()
        med_l = estimate(*large, method=method, window=60).stack().median()
        assert med_s >= 0 and np.isfinite(med_l), f"{method}: bad values"
        assert med_l > med_s, f"{method}: not monotonic in spread ({med_l:.1f} !> {med_s:.1f})"
        assert 0.1 < med_l < 1000, f"{method}: median {med_l:.1f}bp implausible (unit error?)"

    # edge is optional (needs bidask); only assert non-negative if importable
    try:
        import bidask  # noqa: F401
        est = estimate(*large, method="edge", window=60)
        assert (est.stack().dropna() >= 0).all()
        edge_note = f"edge median {est.stack().median():.1f}bp"
    except ImportError:
        edge_note = "edge skipped (bidask not installed)"

    # guards
    for bad in [("nope", 21, large[3]), ("edge", 21, None), ("roll", 1, None)]:
        try:
            estimate(large[0], large[1], large[2], bad[2], method=bad[0], window=bad[1])
            raise AssertionError("expected ValueError/ImportError")
        except (ValueError, ImportError):
            pass

    print("spread_source.quick_test passed")
    print(f"from_bidask exact 5bp OK | estimators monotonic in spread | {edge_note}")


if __name__ == "__main__":
    quick_test()
