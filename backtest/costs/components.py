from __future__ import annotations

from typing import Mapping, Union

import numpy as np
import pandas as pd

from backtest.costs.base import CostModel
from backtest.data.panel import DataView

_BPS = 10_000.0
_TRADING_DAYS = 252


class Commission(CostModel):
    """Flat commission charged in bps of notional or per share traded.

    Pass exactly one of bps or per_share. Per-share derives share count from
    |trade_dollars| / last_price.
    """

    def __init__(self, bps: float = None, per_share: float = None):
        if (bps is None) == (per_share is None):
            raise ValueError("specify exactly one of bps or per_share")
        self.bps = bps
        self.per_share = per_share

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        if self.bps is not None:
            return float(trades.abs().sum() * self.bps / _BPS)
        prices = view.prices.iloc[-1].reindex(trades.index)
        shares = (trades.abs() / prices).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return float(shares.sum() * self.per_share)


class Spread(CostModel):
    """Half-spread in bps. Scalar applies to all assets; mapping is per-asset (missing -> 0)."""

    def __init__(self, half_bps: Union[float, Mapping[str, float], pd.Series]):
        self.half_bps = half_bps

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        if isinstance(self.half_bps, (int, float)):
            return float(trades.abs().sum() * self.half_bps / _BPS)
        rates = pd.Series(self.half_bps).reindex(trades.index).fillna(0.0) / _BPS
        return float((trades.abs() * rates).sum())


class RealizedSpread(CostModel):
    """Time-varying half-spread (bps) charged per bar and per asset.

    The point-in-time analogue of ``Spread``: instead of a constant ``half_bps``,
    the rate varies each bar. The spread is sourced either from a panel FEATURE
    (read PIT via the DataView) or from a supplied ``date x asset`` frame.
    Cost = |trade_dollars| * half_bp(t) / 1e4  (half-spread convention). Build the
    input frame with ``backtest.costs.spread_source`` (from_bidask / estimate).

    Parameters
    ----------
    field : str, default 'spread'
        Panel feature name to read per bar (used when ``half_bps`` is None). The
        feature must be a date x asset frame of half-spread in bps.
    half_bps : pd.DataFrame, optional
        date x asset half-spread (bps) frame, used directly (PIT: last row <= t).
        If given, ``field`` is ignored.
    """

    def __init__(self, field: str = "spread", half_bps: pd.DataFrame = None):
        self.field = field
        self._frame = half_bps

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        if self._frame is not None:
            rates = self._frame.loc[:view.t].iloc[-1].reindex(trades.index).fillna(0.0)
        else:
            rates = view.feature(self.field).iloc[-1].reindex(trades.index).fillna(0.0)
        return float((trades.abs() * rates / _BPS).sum())


class MarketImpact(CostModel):
    """Per-trade impact as a function of trade-size / ADV.

    sqrt:   impact_bps = k * sqrt(|trade| / ADV_notional)
    linear: impact_bps = k * (|trade| / ADV_notional)

    Volume on the panel is interpreted as shares; ADV_notional = median(volume) * last_price.
    """

    def __init__(self, k: float, kind: str = "sqrt", adv_lookback: int = 20):
        if kind not in ("sqrt", "linear"):
            raise ValueError(f"unknown impact kind: {kind!r}")
        self.k = k
        self.kind = kind
        self.adv_lookback = adv_lookback

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        if view.volume is None:
            raise ValueError("MarketImpact requires volume on the data panel")
        prices = view.prices.iloc[-1]
        adv_shares = view.volume.tail(self.adv_lookback).median()
        adv_notional = (adv_shares * prices).reindex(trades.index)
        ratio = (trades.abs() / adv_notional).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if self.kind == "sqrt":
            impact_bps = self.k * np.sqrt(ratio)
        else:
            impact_bps = self.k * ratio
        return float((trades.abs() * impact_bps / _BPS).sum())


class ShortBorrow(CostModel):
    """Annualized borrow rate in bps, charged per bar held on negative positions."""

    def __init__(self, annual_bps: float, trading_days: int = _TRADING_DAYS):
        self.daily_rate = annual_bps / _BPS / trading_days

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        return 0.0

    def holding_cost(self, positions: pd.Series, view: DataView) -> float:
        shorts = positions.clip(upper=0.0).abs()
        return float(shorts.sum() * self.daily_rate)


def _rate_series(rate: Union[float, Mapping, pd.Series], index: pd.Index) -> pd.Series:
    """Broadcast scalar / align Series-or-dict of annual %/yr to `index` (missing asset -> 0)."""
    if isinstance(rate, (int, float)):
        return pd.Series(float(rate), index=index)
    return pd.Series(rate).reindex(index).fillna(0.0)


_SWAP_MODES = {1: "points", "points": "points", 5: "interest", "interest": "interest", "bps": "bps"}
_ROLLOVER_KEYS = ("mode", "long", "short", "hour", "triple_day")


def _md_in(md: str, start: str, end: str) -> bool:
    """Is month-day 'MM-DD' inside [start, end] (both ends included; a range may wrap the new year)."""
    return start <= md <= end if start <= end else (md >= start or md <= end)


class _Rollover:
    """One asset's rollover calendar: the instants (index clock, tz-naive) at which a night of swap is charged,
    and how many nights each one counts (MT5 rule: x3 on the triple day, x0 on the weekend days)."""

    def __init__(self, terms: Mapping):
        miss = [k for k in _ROLLOVER_KEYS if terms.get(k) is None]
        if miss:
            raise ValueError(f"rollover swap terms miss {miss} (no defaults)")
        if terms["mode"] not in _SWAP_MODES:
            raise ValueError(f"swap mode {terms['mode']!r} is not one of {sorted(map(str, _SWAP_MODES))}")
        self.mode = _SWAP_MODES[terms["mode"]]
        if self.mode == "points" and terms.get("point") is None:
            raise ValueError("swap mode points needs 'point' (the instrument's point size)")
        self.long, self.short = float(terms["long"]), float(terms["short"])
        self.point = None if terms.get("point") is None else float(terms["point"])
        h = terms["hour"]
        self.hour, self.seasons = (int(h), []) if not isinstance(h, Mapping) else \
            (int(h["default"]), [(str(a), str(b), int(x)) for a, b, x in h.get("seasons", [])])
        self.tz = terms.get("tz", "America/New_York")
        self.index_tz = terms.get("index_tz", "UTC")
        self.triple = int(terms["triple_day"])                       # MT5 numbering: 0 = Sunday ... 6 = Saturday
        self.weekend = {int(d) for d in terms.get("weekend_days", (6, 0))}
        self._years = None
        self._at = np.array([], dtype="datetime64[ns]")
        self._nights = np.array([])

    def _hour_on(self, day: pd.Timestamp) -> int:
        md = day.strftime("%m-%d")
        for a, b, x in self.seasons:
            if _md_in(md, a, b):
                return x
        return self.hour

    def _build(self, y0: int, y1: int) -> None:
        days = pd.date_range(f"{y0}-01-01", f"{y1}-12-31", freq="D")
        at, nights = [], []
        for d in days:
            mt5_day = (d.dayofweek + 1) % 7                          # python Monday=0 -> MT5 Monday=1, Sunday=0
            n = 3.0 if mt5_day == self.triple else (0.0 if mt5_day in self.weekend else 1.0)
            local = pd.Timestamp(d.year, d.month, d.day, self._hour_on(d)).tz_localize(
                self.tz, nonexistent="shift_forward", ambiguous=True)
            at.append(local.tz_convert(self.index_tz).tz_localize(None))
            nights.append(n)
        self._years, self._at, self._nights = (y0, y1), pd.DatetimeIndex(at).values, np.asarray(nights)

    def nights(self, prev: pd.Timestamp, t: pd.Timestamp) -> float:
        """Nights charged for a bar that runs from just after `prev` up to and including `t`."""
        if self._years is None or prev.year - 1 < self._years[0] or t.year + 1 > self._years[1]:
            lo, hi = prev.year - 1, t.year + 1
            if self._years is not None:
                lo, hi = min(lo, self._years[0]), max(hi, self._years[1])
            self._build(lo, hi)
        i0 = np.searchsorted(self._at, np.datetime64(prev), side="right")
        i1 = np.searchsorted(self._at, np.datetime64(t), side="right")
        return float(self._nights[i0:i1].sum())

    def fraction(self, side_raw: float, price: float) -> float:
        """One night's swap as a fraction of notional, signed as received (negative = you pay).
        points: raw x point / price (MT5 mode 1); interest: raw / 100 / 365 (MT5 mode 5, annual % of the current
        price); bps: raw / 1e4 (basis points per night)."""
        if self.mode == "points":
            return side_raw * self.point / price
        if self.mode == "interest":
            return side_raw / 100.0 / 365.0
        return side_raw / _BPS


class Swap(CostModel):
    """Per-asset, per-SIDE overnight swap / carry on held positions.

    Default (``Swap(swap_long, swap_short, trading_days)``): charged per bar. ``swap_long`` / ``swap_short``:
    annual %/yr **received** for holding a unit long / short (signed; negative = you PAY = a cost, positive = you
    EARN = a credit). Mirrors broker swap semantics (e.g. FTMO ``ftmo_specs``: negative swap = charged). Each may be a
    scalar, dict, or Series per asset. This is the SINGLE source of the per-side swap vector -- the cost-aware
    optimizer weights on exactly the numbers charged here (no parallel cost system).

    At the rollover (``Swap.at_rollover(terms)``): charged only on a bar that crosses the venue's rollover instant,
    as the venue does it. Per asset, ``terms[asset]`` holds:
      mode        1 / "points" (raw x point / price per night), 5 / "interest" (raw = annual % of the current price,
                  / 365 per night), or "bps" (raw = basis points per night)
      long, short raw swap received per night for a unit long / short (signed as the broker gives it)
      point       the instrument's point size (points mode only)
      hour        the rollover hour in ``tz``: an int, or {"default": h, "seasons": [["MM-DD", "MM-DD", h2], ...]}
                  for a calendar that moves the hour between dates (both ends included)
      tz          the clock the hour is stated in (default "America/New_York")
      triple_day  the day charged 3 nights (MT5 numbering, 0 = Sunday ... 6 = Saturday)
      weekend_days days charged 0 nights (MT5 numbering, default [6, 0] = Saturday and Sunday)
      index_tz    the clock of the panel's tz-naive index (default "UTC")
    A bar stamped t is charged for every rollover instant in (previous bar, t]; the first bar of the panel for none.
    Assets without terms pay nothing.

    Generalizes ShortBorrow (a single symmetric rate on shorts only).
    """

    def __init__(self, swap_long, swap_short, trading_days: int = _TRADING_DAYS):
        self.swap_long = swap_long
        self.swap_short = swap_short
        self.trading_days = trading_days
        self._rollover = None

    @classmethod
    def at_rollover(cls, terms: Mapping[str, Mapping]) -> "Swap":
        """Swap charged at each asset's rollover instant (see the class docstring for ``terms``)."""
        roll = {a: _Rollover(t) for a, t in terms.items()}
        obj = cls({a: r.long for a, r in roll.items()}, {a: r.short for a, r in roll.items()})
        obj._rollover = roll
        return obj

    def trade_cost(self, trades: pd.Series, view: DataView) -> float:
        return 0.0

    def _holding_at_rollover(self, positions: pd.Series, view: DataView) -> float:
        idx = view._panel._prices.index
        i = idx.searchsorted(view.t, side="right") - 1
        if i < 1:
            return 0.0
        prev, t = idx[i - 1], idx[i]
        px = None
        cost = 0.0
        for a, p in positions.items():
            r = self._rollover.get(a)
            if r is None or p == 0:
                continue
            n = r.nights(prev, t)
            if n == 0:
                continue
            if px is None:
                px = view._panel._prices.iloc[i]
            f = r.fraction(r.long if p > 0 else r.short, float(px[a]))
            cost += -f * abs(p) * n                         # negative raw = you pay
        return float(cost)

    def holding_cost(self, positions: pd.Series, view: DataView) -> float:
        if self._rollover is not None:
            return self._holding_at_rollover(positions, view)
        longs = positions.clip(lower=0.0)
        shorts = positions.clip(upper=0.0).abs()
        rl = _rate_series(self.swap_long, positions.index) / 100.0 / self.trading_days
        rs = _rate_series(self.swap_short, positions.index) / 100.0 / self.trading_days
        earned = (longs * rl).sum() + (shorts * rs).sum()
        return float(-earned)                       # cost = -(swap received)

    def rate_vectors(self, index: pd.Index):
        """(swap_long, swap_short) as annual-%/yr Series aligned to `index` -- for the optimizer."""
        if self._rollover is not None:
            raise NotImplementedError("rate_vectors is for the per-bar annual-% Swap; an at_rollover Swap holds raw "
                                      "per-night terms in the venue's own units")
        return _rate_series(self.swap_long, index), _rate_series(self.swap_short, index)

    @classmethod
    def from_specs(cls, specs: pd.DataFrame, symbols=None, prices=None,
                   charges_per_year: int = 364, trading_days: int = _TRADING_DAYS) -> "Swap":
        """Decode per-side annual %/yr from an MT5-style spec table (ftmo_specs.parquet).

        points mode:  annual% = raw * point / price * charges_per_year * 100  (price fallback via `prices`)
        interest mode: annual% = raw  (already annual %). `specs` indexed by symbol.
        """
        sl, ss = {}, {}
        for sym in (symbols if symbols is not None else specs.index):
            r = specs.loc[sym]
            for side, out in (("swap_long", sl), ("swap_short", ss)):
                raw = float(r[side])
                if "interest" in str(r["swap_mode"]):
                    out[sym] = raw
                else:
                    price = r["price"] if r["price"] not in (0, None) else float(prices[sym])
                    out[sym] = raw * r["point"] / price * charges_per_year * 100.0
        return cls(pd.Series(sl), pd.Series(ss), trading_days)
