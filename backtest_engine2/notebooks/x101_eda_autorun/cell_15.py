# NOTE (2026-11-21): this notebook used the old Monte Carlo package `backtest.simulation`, which was removed from the
# engine (SPEC_ENGINE Part D). The code below is kept exactly as it ran; it no longer imports. Replacements:
# generators -> `mc_generators`; choosing and validating a generator -> `mc_generators.selection` and the known-answer
# record (`mc_generators/known_answers/RECORD.md`); running a strategy over simulated paths ->
# `mc_generators.MonteCarloEngine`; `run_until_converged` -> `mc_standard.sequential`; `run_batch` ->
# `backtest.engine.batch`. A read-only copy of the old package is kept for the audit only:
# `backtest_engine2/mc_standard/audit/old_simulation`. See `skills/10-simulation.md`.
# ---------------------------------------------------------------------------------------------
# Cell 15 - EDA H2/D14: IS D12'S SIGNIFICANCE MANUFACTURED BY OVERLAP?
#
# Rule pre-committed in cell_15_rule.md, written BEFORE this file existed. Do not edit it.
#
# D12/cell_13 measured IC(l=2,h) on ~127,000 OVERLAPPING 5-min stamps in which neighbours share
# 23h55m of a 24h lookback and nearly all of the forward window. cell_13's rule file explicitly
# declined to claim a p-value or CI and DEFERRED INFERENCE TO THIS ROW. This cell introduces NO new
# horizon, lag, lookback or threshold - it re-prices the UNCERTAINTY of the existing measurement.
#
# FOUR TESTS (all off-menu; cell_15_rule.md states which claim each one tests):
#   T1 effective n   - Bartlett / Bayley-Hammersley, n_eff = n / (1 + 2*sum_k rho_x(k)*rho_f(k)) on RANKS
#   T2 Newey-West    - HAC t on the slope of OLS(z-rank(fwd) ~ z-rank(x)); that slope IS Spearman rho
#   T3 non-overlap   - step-h grid anchored 00:00 UTC, Fisher-z CIs (corroboration, no criterion)
#   T4 block bootstrap - ENGINE PRIMITIVE backtest.simulation.generators.BlockBootstrapGenerator
#
# TWO SWEPT NUISANCE PARAMETERS (HAC truncation, bootstrap block length). NO PIT rule is
# constructible for either - neither enters a signal, position, horizon or return - so per the rule
# file the headline is the WORST CASE over each grid, never the best cell.
#
# PRICE: Binance USD-M BTCUSDT PERP 5-min klines, `close` = TRADE PRINT (not bid/ask/mid/indicative),
#        knowable at close_time. P(u) = close of the bar ending at u. The metrics file's own
#        o/h/l/c/v/n/tbv are NOT read (cell_08 trap: its `c` = P(t+5m)).
# EXPLORE slice only. CONFIRM IS NOT OPENED. No label may reach past the TRAIN bound (purged+asserted).
# ---------------------------------------------------------------------------------------------
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
PKG = r"C:\Users\User\backtest_engine"          # the real `backtest` package sits one level ABOVE
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
for _p in (ROOT, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()

import statsmodels.api as sm
from backtest.simulation.generators import BlockBootstrapGenerator   # ENGINE PRIMITIVE (T4)

TRAIN_LO = pd.Timestamp("2017-08-18")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")
RCOL = "count_long_short_ratio"

DBAND = [4, 8, 12, 24]                # the claim's band; h is NOT swept, criteria COUNT horizons
LAG_BARS = 2                          # D2's licensed lag = D12's operating point. NOT swept here.
LAG = pd.Timedelta(minutes=5 * LAG_BARS)
LOOK = pd.Timedelta(hours=24)         # L, the claim's own lookback
LOOK_H = 24
NBACK = 288                           # 24h / 5min on the regular grid
BARS_PER_H = 12                       # 5-min bars per hour
POPMIN = 2000                         # "populated", as cells 13/14
T_CRIT = 2.0                          # pre-committed, = HXZ's 1.96 rounded UP (stricter, not looser)
NEFF_MIN = 30.0                       # pre-committed floor for believing any normal approximation
B_PATHS = 1000                        # pre-committed
SEED = 101                            # pre-committed in the rule file
EXPECTED_Q = ["2020Q3", "2021Q1", "2021Q3", "2022Q1", "2022Q3", "2023Q1"]
# cell_13's printed pooled ICs at l=2 - this cell must reproduce them (self-consistency assert)
C13_IC = {4: -0.0447, 8: -0.0784, 12: -0.0941, 24: -0.1138}
C13_TOL = 0.0005


def naive_utc15(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def sp15(a, b, nmin=30):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < nmin or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def fisher_ci(r, n, conf=1.96):
    """Fisher-z CI for a correlation on n observations. Honest only if the n are independent."""
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)); se = 1.0 / np.sqrt(n - 3)
    return (float(np.tanh(z - conf * se)), float(np.tanh(z + conf * se)))


def zrank(a):
    r = stats.rankdata(np.asarray(a, dtype=float))
    return (r - r.mean()) / r.std()


def hac_slope_t(x, f, maxlags):
    """T2. OLS of z-scored rank(f) on z-scored rank(x); the slope IS Spearman rho.
    HAC (Newey-West) covariance at `maxlags` BARS."""
    zx, zf = zrank(x), zrank(f)
    X = sm.add_constant(zx)
    res = sm.OLS(zf, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(maxlags)})
    return float(res.params[1]), float(res.tvalues[1]), float(res.bse[1])


def neff_terms(x, f, K):
    """T1. Sum_{k=1..K} rho_x(k)*rho_f(k) on RANKS, for ONE contiguous block (one quarter)."""
    zx = stats.rankdata(np.asarray(x, dtype=float)); zx = zx - zx.mean()
    zf = stats.rankdata(np.asarray(f, dtype=float)); zf = zf - zf.mean()
    vx = float((zx * zx).mean()); vf = float((zf * zf).mean())
    if vx <= 0 or vf <= 0 or len(zx) <= K + 2:
        return np.nan
    s = 0.0
    for k in range(1, K + 1):
        s += (float((zx[:-k] * zx[k:]).mean()) / vx) * (float((zf[:-k] * zf[k:]).mean()) / vf)
    return float(s)


print("=" * 112)
print("CELL 15 - H2/D14: is D12's significance MANUFACTURED BY OVERLAP?")
print("   Same specification as cell_13 (l=2 bars, x = dlogR over 24h). Nothing new is measured;")
print("   the UNCERTAINTY of the existing IC is re-priced under four treatments of the dependence.")
print("=" * 112)

# ---------------- load R (TRAIN slice at read; re-read so the cell stands alone) ----------------
m15 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RCOL])
m15["t"] = naive_utc15(m15["t"])
m15 = m15[(m15["t"] >= TRAIN_LO) & (m15["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m15.index.max() <= TRAIN_HI, m15.index.max()
on_grid = (m15.index.second == 0) & (m15.index.minute % 5 == 0) & (m15.index.microsecond == 0)
m15 = m15[on_grid]
R15 = m15[RCOL].where(m15[RCOL] > 0)
gridR = pd.date_range(R15.index.min(), R15.index.max(), freq="5min")
Rg = R15.reindex(gridR)                      # gaps stay NaN: never bridged, never interpolated
lR15 = np.log(Rg)
x15 = lR15 - lR15.shift(NBACK)
miss_share = 1.0 - float(R15.notna().sum()) / len(gridR)
print(f"R: {R15.index.min()} -> {R15.index.max()}, {int(R15.notna().sum()):,} usable stamps on a "
      f"{len(gridR):,}-stamp regular grid (missing share {miss_share:.4%})")

# ---------------- load perp prices (TRAIN slice at read) ----------------
k15 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet"),
                      columns=["t", "t_close", "close"])
k15["t"] = naive_utc15(k15["t"]); k15["t_close"] = naive_utc15(k15["t_close"])
k15 = k15[(k15["t"] >= TRAIN_LO) & (k15["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo15 = float((k15["t_close"] - k15["t"] == pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).mean())
assert geo15 > 0.9999, geo15
k15["end"] = k15["t"] + pd.Timedelta(minutes=5)
P15 = k15.set_index("end")["close"].astype(float)
assert len(pd.date_range(P15.index.min(), P15.index.max(), freq="5min")) == len(P15), "missing 5m perp bars"
lP15 = np.log(P15)
print(f"perp 5m TRADE PRINTS: {P15.index.min()} -> {P15.index.max()}, {len(P15):,} bars, 0 missing")

# ---------------- EXPLORE sample at the FIXED operating point l=2 ----------------
t_all = x15.dropna().index
qn_all = t_all.year * 4 + t_all.quarter - 1
qper_all = t_all.to_period("Q")
T15 = t_all[((qn_all % 2) == 0) & (t_all >= (qper_all.start_time + pd.Timedelta(hours=24)))]
TQ15 = T15.to_period("Q"); TQS = TQ15.astype(str)
EXPQ = sorted(set(TQS))
assert EXPQ == EXPECTED_Q, EXPQ
te15 = T15 + LAG
lim15 = np.minimum(TQ15.end_time.values, np.datetime64(TRAIN_HI))
xv = x15.reindex(T15).values
print(f"\nEXPLORE stamps after the 24h embargo (before the per-horizon purge): {len(T15):,} in "
      f"{len(EXPQ)} quarters")

DF15, POP = {}, {}
for h in DBAND:
    lab_end = te15 + pd.Timedelta(hours=h)
    purge = lab_end.values <= lim15
    f = (lP15.reindex(lab_end).values - lP15.reindex(te15).values) * 1e4     # bp
    ok = purge & np.isfinite(f) & np.isfinite(xv)
    d = pd.DataFrame({"t": T15[ok], "q": TQS[ok], "x": xv[ok], "f_bp": f[ok]})
    d["nov"] = (d["t"].dt.minute == 0) & (d["t"].dt.second == 0) & (d["t"].dt.hour % h == 0)
    d["hourly"] = (d["t"].dt.minute == 0) & (d["t"].dt.second == 0)
    assert (lab_end[ok] <= TRAIN_HI).all(), f"h={h}: a label reaches past the TRAIN bound"
    cnt = d.groupby("q").size()
    POP[h] = [q for q in EXPQ if cnt.get(q, 0) >= POPMIN]
    DF15[h] = d[d["q"].isin(POP[h])].reset_index(drop=True)
    print(f"  h={h:>2}h: {len(DF15[h]):,} pooled PRIMARY pairs over {len(POP[h])} populated quarters "
          f"| {int(DF15[h]['nov'].sum()):,} non-overlapping | {int(DF15[h]['hourly'].sum()):,} hourly-thinned")
print(f"  latest label instant anywhere: "
      f"{max((DF15[h]['t'].max() + LAG + pd.Timedelta(hours=h)) for h in DBAND)}  (TRAIN bound {TRAIN_HI})")

# ---------------- SELF-CONSISTENCY vs cell_13 BEFORE any inference ----------------
IC0 = {}
for h in DBAND:
    IC0[h], _ = sp15(DF15[h]["x"].values, DF15[h]["f_bp"].values)
print("\nSELF-CONSISTENCY against cell_13's printed pooled IC at l=2 (tolerance 0.0005):")
for h in DBAND:
    print(f"   h={h:>2}h  this cell {IC0[h]:+.6f}   cell_13 {C13_IC[h]:+.4f}   diff {abs(IC0[h]-C13_IC[h]):.6f}")
    assert abs(IC0[h] - C13_IC[h]) < C13_TOL, f"h={h}: disagrees with cell_13 -> DEFECT, not absorbed"
print("   -> the two cells describe the SAME sample. The inference below applies to cell_13's number.")

# ---------------- DECAY-FIRST: per-quarter HAC t BEFORE any pooled number ----------------
print("\n" + "-" * 112)
print("DECAY-FIRST - per-quarter Newey-West t, read BEFORE anything is pooled.")
print(f"   HAC truncation = L+h bars ({LOOK_H}h + h, at {BARS_PER_H} bars/hour). Claim needs t <= {-T_CRIT}.")
QT15 = {}
for h in DBAND:
    Lh = (LOOK_H + h) * BARS_PER_H
    row = {}
    for q in EXPQ:
        dq = DF15[h][DF15[h]["q"] == q]
        if len(dq) < max(200, Lh + 10):
            row[q] = (np.nan, np.nan, len(dq)); continue
        rho_q, t_q, _ = hac_slope_t(dq["x"].values, dq["f_bp"].values, Lh)
        row[q] = (rho_q, t_q, len(dq))
    QT15[h] = row
qdisp = pd.DataFrame(index=EXPQ)
for h in DBAND:
    qdisp[f"IC_{h}h"] = [("nan" if not np.isfinite(QT15[h][q][0]) else f"{QT15[h][q][0]:+.4f}") for q in EXPQ]
    qdisp[f"t_{h}h"] = [("nan" if not np.isfinite(QT15[h][q][1]) else f"{QT15[h][q][1]:+.2f}") for q in EXPQ]
qdisp["n_24h"] = [QT15[24][q][2] for q in EXPQ]
print(qdisp.to_string())
print("   (a quarter left blank at a horizon is not populated there - cells 13/14's 2,000-pair floor)")

# ---------------- T1 effective n, T2 HAC, T3 non-overlapping : pooled ----------------
print("\n" + "-" * 112)
print("POOLED INFERENCE. The NAIVE row is printed only to be knocked down.")
RES = {}
for h in DBAND:
    d = DF15[h]
    n = len(d); r = IC0[h]
    Lh = (LOOK_H + h) * BARS_PER_H
    # --- naive (what overlap would let you believe) ---
    t_naive = r * np.sqrt(max(n - 2, 1)) / np.sqrt(max(1 - r * r, 1e-12))
    ci_naive = fisher_ci(r, n)
    # --- T1 effective n, per quarter then n-weighted (never spliced across quarters) ---
    neff = {}
    for Kmul in (1, 2):
        K = int(Kmul * Lh)
        ss, ws = [], []
        for q in POP[h]:
            dq = d[d["q"] == q]
            s_q = neff_terms(dq["x"].values, dq["f_bp"].values, K)
            if np.isfinite(s_q):
                ss.append(s_q); ws.append(len(dq))
        if not ss:
            neff[Kmul] = (np.nan, np.nan); continue
        s_pool = float(np.average(ss, weights=ws))
        denom = 1.0 + 2.0 * s_pool
        neff[Kmul] = ((n / denom) if denom > 0 else np.nan, denom)
    # --- T2 HAC over the truncation grid (full sweep) ---
    hac = {}
    for mul in (1.0, 1.5, 2.0):
        ml = int(round(mul * Lh))
        slope, t_h, se_h = hac_slope_t(d["x"].values, d["f_bp"].values, ml)
        assert abs(slope - r) < 1e-6, f"h={h}: HAC slope {slope} != Spearman {r}"
        hac[mul] = (ml, t_h, se_h)
    t_wc = max(hac[m][1] for m in hac)          # WORST CASE = least negative t = smallest |t|
    mul_wc = [m for m in hac if hac[m][1] == t_wc][0]
    t_best = min(hac[m][1] for m in hac)
    # --- T3 non-overlapping ---
    dn = d[d["nov"]]
    r_nov, n_nov = sp15(dn["x"].values, dn["f_bp"].values, nmin=10)
    ci_nov = fisher_ci(r_nov, n_nov)
    RES[h] = {"n": n, "r": r, "t_naive": t_naive, "ci_naive": ci_naive, "neff": neff,
              "hac": hac, "t_wc": t_wc, "mul_wc": mul_wc, "t_best": t_best,
              "r_nov": r_nov, "n_nov": n_nov, "ci_nov": ci_nov, "Lh": Lh}

for h in DBAND:
    R_ = RES[h]
    n1, d1 = R_["neff"][1]; n2, d2 = R_["neff"][2]
    print(f"\n  h = {h}h   pooled IC {R_['r']:+.4f}   n = {R_['n']:,}   overlap L+h = {LOOK_H + h}h "
          f"= {R_['Lh']} bars")
    print(f"     NAIVE (rejected as the inference): t = {R_['t_naive']:+.1f}, "
          f"95% CI [{R_['ci_naive'][0]:+.4f}, {R_['ci_naive'][1]:+.4f}], SE = {1/np.sqrt(R_['n']-3):.5f}")
    for Kmul, (ne, dn_) in (("K=L+h", R_["neff"][1]), ("K=2(L+h)", R_["neff"][2])):
        if np.isfinite(ne):
            t_e = np.arctanh(np.clip(R_["r"], -0.999999, 0.999999)) * np.sqrt(max(ne - 3, 1e-9))
            print(f"     T1 n_eff ({Kmul:>9}): {ne:10,.1f}   (1+2*sum = {dn_:+.2f};  n/n_eff = "
                  f"{R_['n']/ne:,.0f}x, i.e. ~1 independent obs per {R_['n']/ne*5/60:,.1f} h)   "
                  f"Fisher t = {t_e:+.2f}")
        else:
            print(f"     T1 n_eff ({Kmul:>9}): UNDEFINED (1+2*sum = {dn_:+.2f} <= 0) - reported, never clipped")
    for mul in (1.0, 1.5, 2.0):
        ml, t_h, se_h = R_["hac"][mul]
        tag = "  <-- WORST CASE (the headline)" if mul == R_["mul_wc"] else ""
        print(f"     T2 HAC maxlags {ml:>5} ({mul:g}x(L+h)): t = {t_h:+.2f}, SE = {se_h:.5f}{tag}")
    print(f"     T3 NON-OVERLAPPING: IC {R_['r_nov']:+.4f} on n = {R_['n_nov']:,}, "
          f"Fisher 95% CI [{R_['ci_nov'][0]:+.4f}, {R_['ci_nov'][1]:+.4f}]   (corroboration; no criterion)")

# ---------------- T4 block bootstrap, ENGINE PRIMITIVE ----------------
print("\n" + "-" * 112)
print("T4 BLOCK BOOTSTRAP - engine primitive backtest.simulation.generators.BlockBootstrapGenerator")
print(f"   Stationary bootstrap (Politis-Romano). Rows resampled JOINTLY, so each (x, fwd) pair stays")
print(f"   intact. Resampled WITHIN each EXPLORE quarter, never across. B = {B_PATHS}, seed {SEED}.")
print(f"   Sample = the primary sample THINNED to one stamp per hour (the generator carries a per-step")
print(f"   Python loop; 127k rows x {B_PATHS} paths is out of budget). Block lengths in HOURLY units.")
BOOT = {}
for h in DBAND:
    d = DF15[h]; dt_ = d[d["hourly"]]
    r_thin, n_thin = sp15(dt_["x"].values, dt_["f_bp"].values)
    bl_fit = {}
    parts = {}
    for q in POP[h]:
        dq = dt_[dt_["q"] == q]
        parts[q] = np.column_stack([dq["x"].values, dq["f_bp"].values])
    g_fit = BlockBootstrapGenerator.fit(np.vstack(list(parts.values())))
    BL = sorted({LOOK_H + h, 2 * (LOOK_H + h), int(g_fit.block_length)})
    res_bl = {}
    for bl in BL:
        draws = {}
        for qi, q in enumerate(POP[h]):
            arr = parts[q]
            if len(arr) <= 5:
                continue
            gen = BlockBootstrapGenerator(real_returns=arr, block_length=int(bl))
            draws[q] = gen.sample(n_paths=B_PATHS, n_steps=len(arr), n_assets=2, seed=SEED + 17 * qi)
        ics = np.empty(B_PATHS)
        for p in range(B_PATHS):
            cat = np.vstack([draws[q][p] for q in draws])
            ics[p] = stats.spearmanr(cat[:, 0], cat[:, 1]).statistic
        lo, hi = np.percentile(ics, [2.5, 97.5])
        res_bl[bl] = (float(lo), float(hi), float(np.mean(ics)), float(hi - lo))
        del draws
    bl_wc = max(res_bl, key=lambda b: res_bl[b][3])          # WIDEST CI = the worst case
    BOOT[h] = {"r_thin": r_thin, "n_thin": n_thin, "res": res_bl, "bl_wc": bl_wc,
               "bl_fit": int(g_fit.block_length), "BL": BL}
    print(f"\n  h = {h}h   thinned IC {r_thin:+.4f} on n = {n_thin:,}  (full-sample IC {IC0[h]:+.4f}; "
          f"thinning re-samples, it does not re-specify)")
    for bl in BL:
        lo, hi, mu, w = res_bl[bl]
        tag = "  <-- WIDEST (the headline)" if bl == bl_wc else ""
        fitm = " [fit() heuristic, reported never preferred]" if bl == BOOT[h]["bl_fit"] else ""
        print(f"     block {bl:>4} h ({bl/(LOOK_H+h):.2g}x(L+h)): 95% CI [{lo:+.4f}, {hi:+.4f}], "
              f"width {w:.4f}, mean {mu:+.4f}{tag}{fitm}")

# ---------------- declared distortions of T2 ----------------
print("\n" + "-" * 112)
print("DECLARED DISTORTIONS (stated in the rule file BEFORE running, quantified here):")
for h in DBAND:
    Lh = RES[h]["Lh"]; n = RES[h]["n"]; nq = len(POP[h])
    splice = (nq - 1) * Lh / (n * Lh)
    print(f"   h={h:>2}h  (i) pooled series splices {nq-1} quarter boundaries: at most "
          f"{(nq-1)*Lh:,} of {n*Lh:,} lagged cross-products = {splice:.4%} of them")
print(f"   (ii) missing-stamp share of the 5-min grid = {miss_share:.4%}, so 'lag k bars' is "
      f"occasionally more than k bars of clock time")

# ---------------- THE PRE-COMMITTED RULE ----------------
band_a = [h for h in DBAND if np.isfinite(RES[h]["t_wc"]) and RES[h]["t_wc"] <= -T_CRIT]
crit_a = len(band_a) >= 3
band_b = [h for h in DBAND if BOOT[h]["res"][BOOT[h]["bl_wc"]][1] < 0.0]
crit_b = len(band_b) >= 3
band_c = [h for h in DBAND if np.isfinite(RES[h]["neff"][2][0]) and RES[h]["neff"][2][0] >= NEFF_MIN]
crit_c = len(band_c) >= 3

tser = [QT15[24][q][1] for q in POP[24] if np.isfinite(QT15[24][q][1])]
signs15 = "".join("+" if v > 0 else "-" for v in tser)
flips15 = int(sum(signs15[i] != signs15[i + 1] for i in range(len(signs15) - 1)))
trend15 = float(stats.spearmanr(np.arange(len(tser)), tser).statistic) if len(tser) >= 3 else np.nan
last2 = tser[-2:]
alternates = flips15 >= 4
decays = (np.isfinite(trend15) and trend15 >= 0.80) and all(v > -1.0 for v in last2)
gate_ref15 = alternates or decays
crit_d = not gate_ref15

band_e = [h for h in DBAND if not (np.isfinite(RES[h]["t_wc"]) and RES[h]["t_wc"] <= -T_CRIT)]
crit_e = len(band_e) >= 2
band_f = [h for h in DBAND if not (BOOT[h]["res"][BOOT[h]["bl_wc"]][1] < 0.0)]
crit_f = len(band_f) >= 2

sign_conflict = [h for h in DBAND if np.isfinite(RES[h]["r_nov"]) and RES[h]["r_nov"] > 0
                 and RES[h]["t_wc"] <= -T_CRIT]

if gate_ref15:
    verdict15 = "REFUTED (decay-first gate)"
elif crit_e or crit_f:
    verdict15 = "REFUTED (the effect is inside noise)"
elif crit_a and crit_b and crit_c and crit_d:
    verdict15 = "SUPPORTED"
else:
    verdict15 = "INCONCLUSIVE"

print("\n" + "=" * 112)
print(f"PRE-COMMITTED RULE (cell_15_rule.md), D = {{4,8,12,24}}h, t floor {-T_CRIT}, n_eff floor {NEFF_MIN:g}")
print(f"  (a) WORST-CASE HAC t <= {-T_CRIT} at >= 3 of 4: {crit_a}   [THE HEADLINE]   "
      f"qualifying: {[f'{h}h' for h in band_a] if band_a else 'none'}")
print(f"      worst-case t by horizon: " + "  ".join(f"{h}h {RES[h]['t_wc']:+.2f}" for h in DBAND))
print(f"  (b) WIDEST bootstrap CI entirely below 0 at >= 3 of 4: {crit_b}   "
      f"qualifying: {[f'{h}h' for h in band_b] if band_b else 'none'}")
print(f"      widest-CI upper bound by horizon: " +
      "  ".join(f"{h}h {BOOT[h]['res'][BOOT[h]['bl_wc']][1]:+.4f}" for h in DBAND))
print(f"  (c) n_eff >= {NEFF_MIN:g} at >= 3 of 4 (conservative K=2(L+h)): {crit_c}   "
      f"qualifying: {[f'{h}h' for h in band_c] if band_c else 'none'}")
print(f"      n_eff by horizon: " + "  ".join(
    f"{h}h {RES[h]['neff'][2][0]:,.0f}" if np.isfinite(RES[h]['neff'][2][0]) else f"{h}h undef" for h in DBAND))
print(f"  (d) decay-first gate on the per-quarter HAC t at 24h: {crit_d}")
print(f"      t series: " + "  ".join(f"{q} {QT15[24][q][1]:+.2f}" for q in POP[24]
                                      if np.isfinite(QT15[24][q][1])))
print(f"      signs {signs15} -> {flips15} flips (ALTERNATES if >= 4: {alternates}); "
      f"trend {trend15:+.2f}, last two {last2} (MONOTONE DECAY: {decays})")
print(f"  (e) REFUTE - worst-case HAC t > {-T_CRIT} at >= 2 of 4: {crit_e}   "
      f"failing: {[f'{h}h' for h in band_e] if band_e else 'none'}")
print(f"  (f) REFUTE - widest bootstrap CI contains 0 at >= 2 of 4: {crit_f}   "
      f"failing: {[f'{h}h' for h in band_f] if band_f else 'none'}")
print(f"  T3 sign conflict with T2/T4 (INCONCLUSIVE trigger): "
      f"{[f'{h}h' for h in sign_conflict] if sign_conflict else 'none'}")
print(f"\n  VERDICT ON D14: {verdict15}")
print("=" * 112)
print("CONTEXT, NOT A RESULT - most favourable HAC truncation by horizon: " +
      "  ".join(f"{h}h {RES[h]['t_best']:+.2f}" for h in DBAND))
print("CONTEXT - the overlap correction shrinks |t| by a factor of: " +
      "  ".join(f"{h}h {abs(RES[h]['t_naive']/RES[h]['t_wc']):.0f}x" for h in DBAND))
print("Trade-print caveat (D3/cell_09) bears on the LEVEL of the IC, not on this row, which re-prices")
print("   its uncertainty. No mid exists on disk inside TRAIN.")

# ---------------- plot ----------------
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, axes = plt.subplots(3, 1, figsize=(12.0, 13.5), gridspec_kw={"height_ratios": [1.0, 1.0, 1.0]})

ax = axes[0]
xq = np.arange(len(EXPQ)); nb = len(DBAND)
for i, h in enumerate(DBAND):
    vals = [QT15[h][q][1] if np.isfinite(QT15[h][q][1]) else np.nan for q in EXPQ]
    cols = [PAL[i * 2] if np.isfinite(v) else "#d9d8d4" for v in vals]
    ax.bar(xq + (i - (nb - 1) / 2) * 0.20, np.nan_to_num(vals), width=0.20, color=cols)
ax.axhline(0, color=GRAY, lw=0.8)
ax.axhline(-T_CRIT, color=GRAY, ls=":", lw=1.0)
ax.text(len(EXPQ) - 0.45, -T_CRIT, f" claim needs t <= {-T_CRIT}", fontsize=7, va="top", color=GRAY)
ax.set_xticks(xq); ax.set_xticklabels(EXPQ, fontsize=9)
ax.set_ylabel("Newey-West t of the IC")
_nq_sig = sum(1 for q in POP[24] if np.isfinite(QT15[24][q][1]) and QT15[24][q][1] <= -T_CRIT)
ax.set_title(f"Read era by era before pooling: at 24h, {_nq_sig} of {len(POP[24])} populated quarters "
             f"clear t <= {-T_CRIT} on their own", loc="left", fontsize=10)
ax.legend(handles=[Patch(color=PAL[i * 2], label=f"h = {h}h") for i, h in enumerate(DBAND)]
          + [Patch(color="#d9d8d4", label="not populated at that h")], frameon=False, fontsize=8)

ax = axes[1]
hh = np.arange(len(DBAND))
ax.bar(hh - 0.26, [abs(RES[h]["t_naive"]) for h in DBAND], width=0.24, color="#d9d8d4",
       label="NAIVE |t| (what overlap would let you believe - rejected)")
ax.bar(hh, [abs(RES[h]["t_wc"]) for h in DBAND], width=0.24, color=PAL[0],
       label="Newey-West |t|, WORST truncation (the headline)")
_te = []
for h in DBAND:
    ne = RES[h]["neff"][2][0]
    _te.append(abs(np.arctanh(RES[h]["r"]) * np.sqrt(max(ne - 3, 1e-9))) if np.isfinite(ne) else 0.0)
ax.bar(hh + 0.26, _te, width=0.24, color=PAL[4], label="effective-n Fisher |t| (T1, conservative K)")
ax.axhline(T_CRIT, color=GRAY, ls=":", lw=1.0)
ax.text(len(DBAND) - 0.55, T_CRIT, f" |t| = {T_CRIT}", fontsize=7, va="bottom", color=GRAY)
ax.set_yscale("log")
ax.set_xticks(hh); ax.set_xticklabels([f"{h}h" for h in DBAND])
ax.set_ylabel("|t|  (log scale)")
_shrink = np.mean([abs(RES[h]["t_naive"] / RES[h]["t_wc"]) for h in DBAND])
ax.set_title(f"Pricing the overlap shrinks |t| by about {_shrink:.0f}x on average - the naive number was "
             f"never the evidence", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
lo24, hi24, mu24, w24 = BOOT[24]["res"][BOOT[24]["bl_wc"]]
for i, h in enumerate(DBAND):
    lo, hi, mu, w = BOOT[h]["res"][BOOT[h]["bl_wc"]]
    ax.plot([lo, hi], [i, i], lw=3.0, color=PAL[i * 2], solid_capstyle="butt")
    ax.plot([IC0[h]], [i], "o", ms=6, color=PAL[i * 2])
    ax.plot([RES[h]["ci_nov"][0], RES[h]["ci_nov"][1]], [i + 0.22, i + 0.22], lw=1.2, color=GRAY)
    ax.plot([RES[h]["r_nov"]], [i + 0.22], "d", ms=4, color=GRAY)
ax.axvline(0, color="black", lw=1.0)
ax.set_yticks(np.arange(len(DBAND))); ax.set_yticklabels([f"{h}h" for h in DBAND])
ax.set_xlabel("Spearman IC")
_nb_excl = len(band_b)
ax.set_title(f"Block bootstrap at its WIDEST block length: the CI excludes zero at {_nb_excl} of "
             f"{len(DBAND)} horizons (grey = non-overlapping sample, Fisher CI)", loc="left", fontsize=10)
ax.legend(handles=[Patch(color=PAL[0], label="thick bar = widest bootstrap 95% CI; dot = full-sample IC"),
                   Patch(color=GRAY, label="thin bar = non-overlapping Fisher 95% CI (T3, corroboration)")],
          frameon=False, fontsize=8, loc="best")

fig.tight_layout()
p15 = cellplot(fig, 15, "d14_overlap_significance")
print("\nplot ->", p15)
