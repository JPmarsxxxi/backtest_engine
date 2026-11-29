"""Isolation arms for arhmm-oil-spread-ou-optimal-exit.

Question: the prior run (notebooks/arhmm_oil_faithful/) reported Sharpe 1.221;
the independent re-implementation (notebooks/arhmm_oil_kl_volterra/) reported
0.655 on identical prices, costs and window. Which single difference produces
the gap?

Each arm below changes exactly ONE thing versus base_strategy.py (a byte-identical
copy of the prior run's faithful_strategy.py). Everything else is held fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from base_strategy import ArhmmOilOuFaithful

COLS = ["BZ=F", "SHANGHAI_CRUDE_FUTURES", "CL=F"]


# --------------------------------------------------------------------------
# Arm 0 — baseline, unmodified
# --------------------------------------------------------------------------
class Arm0_Baseline(ArhmmOilOuFaithful):
    """Prior run exactly as written. Target: reproduce Sharpe 1.221."""
    ARM = "0_baseline"


# --------------------------------------------------------------------------
# Arm 1 — Johansen on WEEKLY data (spec.filters[0]), not daily
# --------------------------------------------------------------------------
class Arm1_Weekly(ArhmmOilOuFaithful):
    ARM = "1_weekly_johansen"

    def _fit_lambda(self, px_train: pd.DataFrame):
        weekly = px_train[COLS].astype(float).resample("W-FRI").last().dropna()
        self._weekly_n = int(len(weekly))
        # identical body to base, but fitted on weekly levels
        j = coint_johansen(weekly.values, det_order=0, k_ar_diff=self.var_lags)
        v = j.evec[:, 0]
        if abs(v[0]) > 1e-12:
            v = v / v[0]
        lamB, lamS, lamW = float(v[0]), float(v[1]), float(v[2])
        # lam0 still from the DAILY levels the strategy actually trades
        Y = px_train[COLS].astype(float).dropna()
        lam0 = -float((lamB * Y["BZ=F"] + lamS * Y["SHANGHAI_CRUDE_FUTURES"]
                       + lamW * Y["CL=F"]).mean())
        self._lam = (lam0, lamB, lamS, lamW)


# --------------------------------------------------------------------------
# Arm 2 — actually run the Johansen RANK test before trading
# --------------------------------------------------------------------------
class Arm2_RankGate(ArhmmOilOuFaithful):
    """Base takes j.evec[:,0] unconditionally. Here: test rank first; if the
    trace statistic cannot reject r=0 at 95%, there is no cointegrating
    relation and the strategy must not trade."""
    ARM = "2_rank_gate"

    def _fit_lambda(self, px_train: pd.DataFrame):
        Y = px_train[COLS].astype(float).dropna()
        j = coint_johansen(Y.values, det_order=0, k_ar_diff=self.var_lags)
        # sequential trace test at 95% (cvt columns are 90/95/99)
        rank = 0
        for r in range(len(j.lr1)):
            if j.lr1[r] > j.cvt[r, 1]:
                rank = r + 1
            else:
                break
        self._rank = int(rank)
        self._trace = [float(x) for x in j.lr1]
        self._cv95 = [float(x) for x in j.cvt[:, 1]]
        v = j.evec[:, 0]
        if abs(v[0]) > 1e-12:
            v = v / v[0]
        lamB, lamS, lamW = float(v[0]), float(v[1]), float(v[2])
        lam0 = -float((lamB * Y["BZ=F"] + lamS * Y["SHANGHAI_CRUDE_FUTURES"]
                       + lamW * Y["CL=F"]).mean())
        self._lam = (lam0, lamB, lamS, lamW)

    def generate_weights(self, data, t) -> pd.Series:
        if getattr(self, "_rank", 1) == 0:
            return pd.Series(0.0, index=data.prices.columns)
        return super().generate_weights(data, t)


# --------------------------------------------------------------------------
# Arm 3 — do not silently clamp the AR persistence at 0.999
# --------------------------------------------------------------------------
class Arm3_NoClamp(ArhmmOilOuFaithful):
    """Base does np.clip(a, 1e-4, 0.999). If the raw fit is at/above 1 the
    series has a unit root, there is no OU limit, and theta = gamma/(1-alpha)
    is meaningless. Record the raw value; clamp only just below 1 so the
    degeneracy shows up in the result instead of being hidden."""
    ARM = "3_no_alpha_clamp"

    def _fit_arhmm(self, S: pd.Series):
        s = S.dropna().astype(float)
        mod = MarkovAutoregression(s.values, k_regimes=self.N_regimes,
                                   order=1, switching_ar=True)
        with np.errstate(all="ignore"):
            res = mod.fit(maxiter=200, disp=False)
        pmap = {n: float(v) for n, v in
                zip(list(res.model.param_names), np.asarray(res.params).ravel())}
        shared_sig2 = pmap.get("sigma2", None)
        gammas, alphas, etas, raw = [], [], [], []
        for i in range(self.N_regimes):
            g = pmap.get(f"const[{i}]", 0.0)
            a = pmap.get(f"ar.L1[{i}]", 0.9)
            sig2 = pmap.get(f"sigma2[{i}]", shared_sig2 if shared_sig2 is not None else 1.0)
            raw.append(float(a))
            gammas.append(g)
            alphas.append(float(np.clip(a, 1e-4, 0.99999)))   # <- only change
            etas.append(float(np.sqrt(max(sig2, 1e-12))))
        self._raw_alpha = raw
        self._ar = list(zip(gammas, alphas, etas))
        P = np.asarray(res.regime_transition, dtype=float)
        while P.ndim > 2:
            P = P.reshape(P.shape[0], P.shape[1], -1)[..., 0]
        if P.shape != (self.N_regimes, self.N_regimes):
            P = np.full((self.N_regimes, self.N_regimes), 1.0 / self.N_regimes)
        self._P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        self._pi = np.full(self.N_regimes, 1.0 / self.N_regimes)
        fp = np.asarray(res.filtered_marginal_probabilities)[-1]
        self._filt = fp / fp.sum()


# --------------------------------------------------------------------------
# Arm 5 — let volatility differ across regimes (spec's eta(X_t))
# --------------------------------------------------------------------------
class Arm5_SwitchingVar(ArhmmOilOuFaithful):
    """Base passes switching_ar=True but NOT switching_variance=True, so both
    regimes are forced to share one sigma (hence eta identical to 16 digits).
    The spec's eta is regime-dependent."""
    ARM = "5_switching_variance"

    def _fit_arhmm(self, S: pd.Series):
        s = S.dropna().astype(float)
        mod = MarkovAutoregression(s.values, k_regimes=self.N_regimes, order=1,
                                   switching_ar=True, switching_variance=True)  # <- change
        with np.errstate(all="ignore"):
            res = mod.fit(maxiter=200, disp=False)
        pmap = {n: float(v) for n, v in
                zip(list(res.model.param_names), np.asarray(res.params).ravel())}
        shared_sig2 = pmap.get("sigma2", None)
        gammas, alphas, etas, raw = [], [], [], []
        for i in range(self.N_regimes):
            g = pmap.get(f"const[{i}]", 0.0)
            a = pmap.get(f"ar.L1[{i}]", 0.9)
            sig2 = pmap.get(f"sigma2[{i}]", shared_sig2 if shared_sig2 is not None else 1.0)
            raw.append(float(a))
            gammas.append(g)
            alphas.append(float(np.clip(a, 1e-4, 0.999)))
            etas.append(float(np.sqrt(max(sig2, 1e-12))))
        self._raw_alpha = raw
        self._ar = list(zip(gammas, alphas, etas))
        P = np.asarray(res.regime_transition, dtype=float)
        while P.ndim > 2:
            P = P.reshape(P.shape[0], P.shape[1], -1)[..., 0]
        if P.shape != (self.N_regimes, self.N_regimes):
            P = np.full((self.N_regimes, self.N_regimes), 1.0 / self.N_regimes)
        self._P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        self._pi = np.full(self.N_regimes, 1.0 / self.N_regimes)
        fp = np.asarray(res.filtered_marginal_probabilities)[-1]
        self._filt = fp / fp.sum()


# Arm 4 (RiskConfig) needs no subclass — it is a config change applied in run_arms.py
ARMS = [Arm0_Baseline, Arm1_Weekly, Arm2_RankGate, Arm3_NoClamp, Arm5_SwitchingVar]
