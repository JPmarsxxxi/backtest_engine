"""EDA#2 strategies (Step 2 expressions, hunts/2026-09-30_crypto-cost10/step2/EXPRESSIONS.md).

Both read ONLY the DataView they are handed (prices/volume up to t). Stamps are bar CLOSE times (Cell 1), so the daily
boundary E = t.floor("D") (00:00 UTC) is the close of the day's 23:00 bar, known at E. A day's return / volume counts only if
all 24 hourly closes of that day are present (gaps are never filled).
"""
import numpy as np
import pandas as pd

from backtest.risk.config import RiskConfig
from backtest.strategy.base import Strategy

RISK_G1 = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0)   # G = 1.0 x equity (user, 2026-09-30)


def ftmo_scheduled_gap(stamps):
    """True for hourly CLOSE stamps inside FTMO's fixed Saturday windows (measured 2022-01..2023-11, user rule (b),
    2026-10-04): bars closing 06:00-11:00 New York (weekly maintenance) and 18:00 New York (rollover hour).
    A price may be MISSING there without voiding the day - nothing is filled; the day's return still needs both 00:00
    end prices. Pure calendar rule: uses no data, so it cannot look ahead."""
    ny = pd.DatetimeIndex(stamps).tz_convert("America/New_York")
    return pd.Series((ny.dayofweek == 5) & (((ny.hour >= 6) & (ny.hour <= 11)) | (ny.hour == 18)), index=stamps)


def daily_panel(prices, volume=None, end=None):
    """Daily log returns (and quote volume) for complete UTC days ending at or before `end` (a 00:00 stamp).
    Day d is labelled by its END stamp (00:00 of d+1). Complete = every hour has a price, except hours inside FTMO's
    scheduled Saturday windows (ftmo_scheduled_gap)."""
    p = prices.loc[:end] if end is not None else prices
    if p.empty:                                        # nothing known yet (first bars of the run)
        e = pd.DataFrame(columns=prices.columns, dtype=float, index=pd.DatetimeIndex([], tz=prices.index.tz))
        return {"r": e, "v": e.copy()} if volume is not None else {"r": e}
    grid = pd.date_range(p.index.min(), p.index.max(), freq="h")
    p = p.reindex(grid)                                # hours absent for every coin become explicit NaN (not filled)
    allowed = ftmo_scheduled_gap(grid)
    # hourly bar close at h belongs to the day ending at ceil(h, D); the 00:00 close closes the previous day
    key = p.index.ceil("D")
    ok = p.notna().values | (allowed.values[:, None] & p.isna().values)
    cnt = pd.DataFrame(ok.astype(int), index=p.index, columns=p.columns).groupby(key).sum()
    at_end = p.reindex(cnt.index)                      # the 00:00 stamp = close of the day's 23:00 bar
    full = cnt >= 24
    r = np.log(at_end / at_end.shift(1)).where(full & full.shift(1, fill_value=False))
    r = r.where(r.index.to_series().diff().eq(pd.Timedelta("1D")), axis=0)
    out = {"r": r}
    if volume is not None:
        v = volume.loc[:end] if end is not None else volume
        vd = v.groupby(v.index.ceil("D")).sum(min_count=24)
        out["v"] = vd.reindex(cnt.index).where(full)
    return out


def h7_weights_table(r, q=0.10, lookback=365, minp=180, G=1.0):
    thr = r.rolling(lookback, min_periods=minp).quantile(q).shift(1)
    sig = (r < thr).astype(float)
    n = sig.sum(axis=1)
    return sig.div(n.where(n > 0), axis=0).fillna(0.0) * G


def h2_weights_table(r, v, q=0.67, vol_win=30, minp_vol=20, minp_q=90, G=1.0):
    med = v.rolling(vol_win, min_periods=minp_vol).median().shift(1)
    shock = np.log(v / med).mean(axis=1, skipna=True)
    thr = shock.expanding(minp_q).quantile(q).shift(1)
    high = shock > thr
    live = r.notna().sum(axis=1)
    w = (-np.sign(r)).div(live.where(live > 0), axis=0).fillna(0.0) * G
    return w.where(high, 0.0)


def hour_k_schedule(k):
    def f(dates):
        return dates[dates.hour == k]
    return f


class _Base(Strategy):
    risk = RISK_G1

    def __init__(self, k=0, G=1.0):
        self.k, self.G = k, G
        self.rebalance_frequency = hour_k_schedule(k)

    def _end(self, t):
        return t.floor("D")                         # last completed day boundary at or before t


class CrashRebound(_Base):
    """H7: long coins whose last complete UTC day returned below their trailing-365d 10th percentile; 24h hold."""

    def generate_weights(self, data, t):
        assert data.prices.index.max() <= t, "look-ahead: view extends past t"
        d = daily_panel(data.prices, end=self._end(t))
        w = h7_weights_table(d["r"], G=self.G)
        return w.iloc[-1] if len(w) and w.index[-1] == self._end(t) else pd.Series(0.0, index=data.prices.columns)


def btc_wild(prices, btc="BTCUSD", win=30, minp=25, min_hist=90):
    """PREREG_vol_filter.md (2026-10-04): at each 00:00 UTC stamp E, BTC 30-day vol (std of daily log returns of the
    00:00 closes x sqrt(365)) > the expanding median of that vol over PRIOR days (min 90). Uses closes up to E only."""
    b = prices[btc][prices.index.hour == 0].dropna()
    vol = np.log(b).diff().rolling(win, min_periods=minp).std() * np.sqrt(365)
    cut = vol.expanding(min_hist).median().shift(1)
    return (vol > cut).rename("wild")


def h7_vf_weights_table(r, wild, **kw):
    w = h7_weights_table(r, **kw)
    return w.mul(wild.reindex(w.index).fillna(False).astype(float), axis=0)


class CrashReboundVolFilter(CrashRebound):
    """H7 + pre-registered volatility filter: enter only when btc_wild is True at the day boundary E."""

    def generate_weights(self, data, t):
        w = super().generate_weights(data, t)
        wild = btc_wild(data.prices.loc[:self._end(t)])
        on = len(wild) and wild.index[-1] == self._end(t) and bool(wild.iloc[-1])
        return w if on else w * 0.0


class VolShockReversal(_Base):
    """H2: on panel volume-shock days, short each coin's day move (-sign r) equal-weight; 24h hold."""

    def required_data(self):
        return {"prices": None, "volume": None}

    def generate_weights(self, data, t):
        assert data.prices.index.max() <= t, "look-ahead: view extends past t"
        d = daily_panel(data.prices, data.volume, end=self._end(t))
        w = h2_weights_table(d["r"], d["v"], G=self.G)
        return w.iloc[-1] if len(w) and w.index[-1] == self._end(t) else pd.Series(0.0, index=data.prices.columns)
