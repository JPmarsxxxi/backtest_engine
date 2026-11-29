"""Engine-facing Strategy for spec `arhmm-oil-spread-ou-optimal-exit`.

Wires together:
  kl_spread_arhmm.JohansenSpread   3-leg cointegration spread, weekly Johansen, lambda frozen at t_B
  kl_spread_arhmm.ARHMM            N=2 regime AR(1), filter-based EM with exponential forgetting
  kl_volterra                      Kitapbayev-Leung finite-horizon free boundaries

Rule (spec entry_logic / exit_logic):
  ENTRY  when flat and S_t falls outside the PredI one-step interval
         E[S_t|F_{t-1}] +/- |q_{a/2}| sqrt(Var),  a = bandwidth_alpha
         direction  S_t > 0 -> SHORT lambda,  S_t < 0 -> LONG lambda
         gated by the a-1701 entry boundary: long requires S_t <= b^{1,E}, short requires
         S_t >= b^{2,E}.  (Both are the CONSTANT x* / -x*(theta->-theta); see kl_volterra.)
  EXIT   first of:  (a) OU free boundary  long: S_t >= b^{1,L}(tau)   short: S_t <= b^{2,L}(tau)
                    (b) PredI band re-cross (S_t back inside the interval)
                    (c) hard flat at horizon T (per-trade clock, T_years * bars_per_year bars)
  WEIGHTS  w_i = dir * lam_i * F_i(t) / G_t,  G_t = |l0| + sum_k |lam_k| F^k_t

Regime rule for the OU parameters is switchable ("live" = current filtered regime each bar,
"frozen" = the regime in force at entry) because the spec contradicts itself on this point.

Written blind to notebooks/arhmm_oil_faithful/faithful_strategy.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest.strategy import Strategy
from backtest.risk import RiskConfig

from kl_spread_arhmm import JohansenSpread, ARHMM, ar_to_ou
from kl_volterra import long_boundaries, short_boundaries

FLAT, LONG, SHORT = 0, 1, -1


class KLVolterraOilStrategy(Strategy):
    """PredI entry gated by a-1701 entry boundary; exit races b^L, PredI re-cross and horizon T."""

    rebalance_frequency = "daily"
    # PROTOCOL: max_position=None so the 20% default clip cannot break the cointegration hedge
    # ratio (the Brent leg alone is ~51% of gross). max_gross stays as an inert safety net --
    # gross is (G_t - |l0|)/G_t < 1 by construction of the spec's own normalisation.
    risk = RiskConfig(max_position=None, max_gross=1.0, max_net=1.0)

    def __init__(self, t_B, numeraire="BZ=F", var_lags=2, bandwidth_alpha=0.20, m=10,
                 n_states=2, ols_init_points=20, pi_11_init=0.6, pi_22_init=0.5,
                 decay=0.99863, T_years=1.0, r_annual=0.01, n_volterra=500,
                 bars_per_year=252, regime_rule="live", use_ou_exit=True, delta=1.0):
        self.t_B = pd.Timestamp(t_B)
        self.numeraire = numeraire
        self.var_lags = var_lags
        self.bandwidth_alpha = bandwidth_alpha
        self.m = m
        self.n_states = n_states
        self.ols_init_points = ols_init_points
        self.pi_11_init = pi_11_init
        self.pi_22_init = pi_22_init
        self.decay = decay
        self.T_years = T_years
        self.r_annual = r_annual
        self.n_volterra = n_volterra
        self.bars_per_year = bars_per_year
        if regime_rule not in ("live", "frozen"):
            raise ValueError("regime_rule must be 'live' or 'frozen'")
        self.regime_rule = regime_rule
        self.use_ou_exit = use_ou_exit
        self.delta = delta

        self.q = float(norm.ppf(1.0 - bandwidth_alpha / 2.0))
        self.T_days = float(T_years * bars_per_year)
        self.r_daily = float(r_annual) / bars_per_year
        self.h_grid = self.T_days / n_volterra

        self._reset_state()
        self.js: JohansenSpread | None = None
        self.hmm: ARHMM | None = None
        self._bnd_cache: dict = {}
        self.log: list = []

    def __repr__(self):
        return (f"KLVolterraOilStrategy(t_B={self.t_B.date()}, numeraire={self.numeraire!r}, "
                f"var_lags={self.var_lags}, bandwidth_alpha={self.bandwidth_alpha}, m={self.m}, "
                f"n_states={self.n_states}, ols_init={self.ols_init_points}, decay={self.decay}, "
                f"T_years={self.T_years}, r_annual={self.r_annual}, n_volterra={self.n_volterra}, "
                f"regime_rule={self.regime_rule!r}, use_ou_exit={self.use_ou_exit})")

    def required_data(self):
        # generate_weights reads only prices; volume is declared so Engine.__init__ fails fast
        # if the panel cannot support the mandatory LiquidityCap (PROTOCOL section 6).
        return {"prices": None, "volume": None}

    def _reset_state(self):
        self.pos = FLAT
        self.entry_i = -1
        self.entry_regime = -1
        self.entry_S = np.nan
        self._last_fit_len = -1
        self._n_trades = 0
        self._last_n = -1

    # ------------------------------------------------------------------ fit
    def fit(self, data) -> None:
        # Use the DataView's own extent, NOT a hardcoded < t_B cut. The engine calls
        # fit(data.as_of(train[-1])), so prices are already truncated to the fold's train window.
        # Hardcoding t_B is identical for the single-path run (train[-1] < t_B) but silently
        # discards most of the train window under CPCV, where each fold has its own split.
        px = data.prices.dropna(how="any")
        self.js = JohansenSpread(numeraire=self.numeraire, var_lags=self.var_lags,
                                 det_order=0).fit(px)
        S = self.js.spread(px).to_numpy()
        self.hmm = ARHMM(n_states=self.n_states, ols_init_points=self.ols_init_points,
                         pi_11_init=self.pi_11_init, pi_22_init=self.pi_22_init,
                         decay=self.decay).fit(S)
        self._last_fit_len = len(S)
        self._reset_state()
        self._last_fit_len = len(S)
        self.log.append({"event": "fit", "n_train": len(S), "rank": self.js.rank,
                         "lam": {k: float(v) for k, v in self.js.lam.items()},
                         "l0": float(self.js.l0), "alpha": self.hmm.alpha.tolist(),
                         "eta": self.hmm.eta.tolist(), "gamma": self.hmm.gamma.tolist()})

    # ------------------------------------------------------------------ boundaries
    def _boundaries(self, regime: int, direction: int):
        """(entry_boundary, exit_boundary) arrays on the tau grid, or None if no valid OU."""
        o = ar_to_ou(float(self.hmm.gamma[regime]), float(self.hmm.alpha[regime]),
                     float(self.hmm.eta[regime]), self.delta)
        if o is None:
            return None
        mu, th, sg = o
        key = (direction, round(mu, 8), round(th, 8), round(sg, 8))
        hit = self._bnd_cache.get(key)
        if hit is None:
            fn = long_boundaries if direction == LONG else short_boundaries
            hit = fn(mu, th, sg, self.r_daily, self.T_days, self.n_volterra)
            self._bnd_cache[key] = hit
        return hit

    def _boundary_at(self, arr, tau_days: float) -> float:
        """Linear interpolation of a boundary on the N_volterra grid at exact remaining days."""
        x = min(max(tau_days / self.h_grid, 0.0), float(self.n_volterra))
        lo = int(np.floor(x))
        hi = min(lo + 1, self.n_volterra)
        w = x - lo
        return float(arr[lo] * (1.0 - w) + arr[hi] * w)

    # ------------------------------------------------------------------ weights
    def _lambda_weights(self, row: pd.Series, direction: int) -> pd.Series:
        lam = self.js.lam
        g = abs(self.js.l0) + float((lam.abs() * row[lam.index]).sum())
        w = direction * lam * row[lam.index] / g
        return w.astype(float)

    def generate_weights(self, data, t):
        px = data.prices.dropna(how="any")
        assets = data.assets
        if self.js is None or self.hmm is None or len(px) < self.ols_init_points + 2:
            return pd.Series(0.0, index=assets)

        S = self.js.spread(px)
        n = len(S)

        # ---- CPCV segment-boundary guard. MultiPathEngine runs a separate Engine.run per
        # contiguous test segment, resetting positions and cash, but reuses this same strategy
        # instance (07-multipath.md 4.1). Rebalancing is daily, so n advances by exactly 1 on a
        # normal bar; a jump means we crossed into a new segment and the engine has zeroed the
        # book underneath us. Force our own state flat so we never believe we hold a position
        # the engine does not have.
        if self._last_n > 0 and n - self._last_n > 1 and self.pos != FLAT:
            self.log.append({"event": "segment_reset", "t": t, "i": n - 1, "dir": self.pos,
                             "gap_bars": int(n - self._last_n)})
            self.pos, self.entry_i, self.entry_regime, self.entry_S = FLAT, -1, -1, np.nan
        self._last_n = n

        # ---- online filter-based EM, re-batched every m bars on an exponentially-weighted
        #      expanding window (PIT-clean: only data up to t)
        if n - self._last_fit_len >= self.m:
            self.hmm = ARHMM(n_states=self.n_states, ols_init_points=self.ols_init_points,
                             pi_11_init=self.pi_11_init, pi_22_init=self.pi_22_init,
                             decay=self.decay).fit(S.to_numpy())
            self._last_fit_len = n
            self._bnd_cache.clear()

        # ---- filtered regime and the PredI one-step interval
        xi, _ = self.hmm.filter(S.to_numpy())
        reg_prev = int(xi[-1].argmax())              # X_hat_{t-1} (MAP), governs the t-1 -> t step
        s_prev = float(S.iloc[-2])
        s_now = float(S.iloc[-1])
        mean, sd, lo, hi = self.hmm.predict_interval(s_prev, reg_prev, self.q)
        outside = (s_now < lo) or (s_now > hi)

        i_now = n - 1
        reg_use = reg_prev if self.regime_rule == "live" else self.entry_regime

        # ---------------------------------------------------------- open position: exit checks
        if self.pos != FLAT:
            held = i_now - self.entry_i
            tau_days = self.T_days - held
            reason = None
            if held >= self.T_days:
                reason = "horizon_T"
            elif not outside:
                reason = "predi_recross"
            elif self.use_ou_exit and reg_use >= 0:
                bnd = self._boundaries(reg_use, self.pos)
                if bnd is not None:
                    _, bL = bnd
                    lvl = self._boundary_at(bL, tau_days)
                    if self.pos == LONG and s_now >= lvl:
                        reason = "ou_boundary"
                    elif self.pos == SHORT and s_now <= lvl:
                        reason = "ou_boundary"
            if reason is not None:
                self.log.append({"event": "exit", "t": t, "i": i_now, "reason": reason,
                                 "S": s_now, "entry_S": self.entry_S, "dir": self.pos,
                                 "held": held, "regime": reg_use})
                self.pos = FLAT
                self.entry_i, self.entry_regime, self.entry_S = -1, -1, np.nan
                return pd.Series(0.0, index=assets)
            return self._lambda_weights(px.iloc[-1], self.pos).reindex(assets).fillna(0.0)

        # ---------------------------------------------------------- flat: entry checks
        if not outside:
            return pd.Series(0.0, index=assets)
        direction = SHORT if s_now > 0 else LONG

        gate = "no_ou"                                # PredI-only when the regime has no OU map
        bnd = self._boundaries(reg_prev, direction)
        if bnd is not None:
            bE, _ = bnd
            lvl = self._boundary_at(bE, self.T_days)
            if direction == LONG and not (s_now <= lvl):
                self.log.append({"event": "entry_rejected", "t": t, "dir": direction,
                                 "S": s_now, "bE": lvl, "regime": reg_prev})
                return pd.Series(0.0, index=assets)
            if direction == SHORT and not (s_now >= lvl):
                self.log.append({"event": "entry_rejected", "t": t, "dir": direction,
                                 "S": s_now, "bE": lvl, "regime": reg_prev})
                return pd.Series(0.0, index=assets)
            gate = "ou_ok"

        # record how far the OU exit boundary sits from the entry level, so we can measure
        # whether it was ever reachable within the trade's actual life
        bL_entry = np.nan
        if bnd is not None:
            bL_entry = self._boundary_at(bnd[1], self.T_days)

        self.pos = direction
        self.entry_i = i_now
        self.entry_regime = reg_prev
        self.entry_S = s_now
        self._n_trades += 1
        self.log.append({"event": "entry", "t": t, "i": i_now, "dir": direction, "S": s_now,
                         "regime": reg_prev, "gate": gate, "mean": mean, "lo": lo, "hi": hi,
                         "bL_at_entry": bL_entry, "band_width": hi - lo})
        return self._lambda_weights(px.iloc[-1], direction).reindex(assets).fillna(0.0)
