# ---------------------------------------------------------------------------------------------
# Cell 14 - EDA H2/D13: IS D12'S EFFECT A STAMP / PRINT ARTIFACT?
#
# Rule pre-committed in cell_14_rule.md, written BEFORE this file and never edited after.
#
# TEST : D12's Spearman IC recomputed as the ENTRY INSTANT is walked forward - a lead-lag
#        cross-correlation in the EXECUTION LAG (skill-14c menu row "X predicts forward Y ->
#        IC at horizons; lead-lag cross-correlation").
#        x(t) = log R(t) - log R(t-24h);  entry t_e(l) = t + 5*l minutes;
#        fwd(l,h) = log P(t_e+h) - log P(t_e)   (the WHOLE window moves with the lag; h fixed).
#        Lags l in {0,1,2,3,6,12} bars: {0,1} DIAGNOSTIC ONLY (D2 did not license acting there),
#        {2,3,6,12} IMPLEMENTABLE, l=2 is D12's operating point.
#        Horizons h in {4,8,12,24}h - all reported, none selected (criteria COUNT horizons).
#        EXPLORE slice ONLY (x101_SPLITS: Q1+Q3), 24h embargo, purge recomputed per (l,h).
#        Quarter table read BEFORE any pooled number (decay-first).
# PRICE: Binance USD-M BTCUSDT PERP 5-min klines, `close` = TRADE PRINT (not bid/ask/mid/indicative),
#        knowable at close_time. P(u) = close of the bar ending at u. No BTC quote exists on disk
#        inside TRAIN (cell_03), so this is print-to-print; THIS CELL is the tighter test D3 deferred.
#        The metrics file's own o/h/l/c/v/n/tbv are NOT read (cell_08 trap: its `c` = P(t+5m)).
# CONFIRM IS NOT OPENED BY THIS CELL. No label may reach past the TRAIN bound (purged + asserted).
# ---------------------------------------------------------------------------------------------
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()

TRAIN_LO = pd.Timestamp("2017-08-18")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")
RCOL = "count_long_short_ratio"

LAGS = [0, 1, 2, 3, 6, 12]            # bars of 5 min. full sweep, all reported
LAGS_DIAG = [0, 1]                    # NOT implementable (D2 licensed 2 bars); cliff diagnostics only
LAGS_IMPL = [2, 3, 6, 12]             # implementable; the PIT rule may choose only from here
L_OP = 2                              # D12's operating point
DBAND = [4, 8, 12, 24]                # the claim's band. h is NOT swept: criteria COUNT horizons
LOOK = pd.Timedelta(hours=24)         # the claim's own lookback (D10 sweeps L, not this cell)
NBACK = 288                           # 24h / 5min on the regular grid
POPMIN = 2000                         # "populated", cell_13's threshold
ICT = 0.02                            # size floor, cell_13's, unchanged
RET_SUP, RET_REF = 0.80, 0.60         # retention_1 thresholds (geometry; see rule file)
EXPECTED_Q = ["2020Q3", "2021Q1", "2021Q3", "2022Q1", "2022Q3", "2023Q1"]
# cell_13's printed pooled IC at l=2, for the self-consistency assert (tolerance 0.0005)
C13_IC = {4: -0.0447, 8: -0.0784, 12: -0.0941, 24: -0.1138}


def naive_utc14(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def sp14(a, b, nmin=30):
    """Spearman rank IC and n. NaN where undefined."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < nmin or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


print("=" * 112)
print("CELL 14 - H2/D13: is D12's forward IC a STAMP / PRINT artifact?")
print("   The same IC, recomputed as the ENTRY is walked forward. A cliff between l=0 and l=1 -> artifact.")
print("=" * 112)

# ---------------- load R (TRAIN slice at read) - identical code path to cell_13 ----------------
m14 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RCOL])
m14["t"] = naive_utc14(m14["t"])
m14 = m14[(m14["t"] >= TRAIN_LO) & (m14["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m14.index.max() <= TRAIN_HI, m14.index.max()
on_grid = (m14.index.second == 0) & (m14.index.minute % 5 == 0) & (m14.index.microsecond == 0)
m14 = m14[on_grid]
R14 = m14[RCOL].where(m14[RCOL] > 0)
gridR = pd.date_range(R14.index.min(), R14.index.max(), freq="5min")
Rg = R14.reindex(gridR)                       # gaps stay NaN: never bridged, never interpolated
lR14 = np.log(Rg)
x14 = lR14 - lR14.shift(NBACK)
print(f"R: {R14.index.min()} -> {R14.index.max()}, {int(R14.notna().sum()):,} usable 5-min stamps "
      f"(cell_12/cell_13 counted 261,580 under this same filter)")

# ---------------- load perp prices (TRAIN slice at read) ----------------
k14 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet"),
                      columns=["t", "t_close", "close"])
k14["t"] = naive_utc14(k14["t"]); k14["t_close"] = naive_utc14(k14["t_close"])
k14 = k14[(k14["t"] >= TRAIN_LO) & (k14["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo14 = float((k14["t_close"] - k14["t"] == pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).mean())
assert geo14 > 0.9999, geo14
k14["end"] = k14["t"] + pd.Timedelta(minutes=5)          # instant u at which close = P(u)
P14 = k14.set_index("end")["close"].astype(float)
assert len(pd.date_range(P14.index.min(), P14.index.max(), freq="5min")) == len(P14), "missing 5m perp bars"
lP14 = np.log(P14)
print(f"perp 5m TRADE PRINTS: bar ends {P14.index.min()} -> {P14.index.max()}, {len(P14):,} bars, 0 missing")

# ---------------- EXPLORE sample: embargo now, purge per (lag, horizon) ----------------
t_all = x14.dropna().index
qn_all = t_all.year * 4 + t_all.quarter - 1
is_exp = (qn_all % 2) == 0
qper_all = t_all.to_period("Q")
emb = t_all >= (qper_all.start_time + pd.Timedelta(hours=24))
T14 = t_all[is_exp & emb]
TQ14 = T14.to_period("Q")
TQS = TQ14.astype(str)
EXPQ = sorted(set(TQS))
assert EXPQ == EXPECTED_Q, EXPQ
print(f"\nEXPLORE stamps after the 24h embargo (before any purge): {len(T14):,} in {len(EXPQ)} quarters: "
      + ", ".join(f"{q} {int((TQS == q).sum()):,}" for q in EXPQ))

lim14 = np.minimum(TQ14.end_time.values, np.datetime64(TRAIN_HI))
xv14 = x14.reindex(T14).values

DF14 = {}
for L in LAGS:
    te = T14 + pd.Timedelta(minutes=5 * L)
    lp_e = lP14.reindex(te).values
    for h in DBAND:
        lab_end = te + pd.Timedelta(hours=h)
        purge = lab_end.values <= lim14
        f = (lP14.reindex(lab_end).values - lp_e) * 1e4                     # bp
        ok = purge & np.isfinite(f) & np.isfinite(xv14)
        d = pd.DataFrame({"t": T14[ok], "q": TQS[ok], "x": xv14[ok], "f_bp": f[ok]})
        d["nov"] = (d["t"].dt.minute == 0) & (d["t"].dt.second == 0) & (d["t"].dt.hour % h == 0)
        assert (lab_end[ok] <= TRAIN_HI).all(), f"l={L} h={h}: a label reaches past the TRAIN bound"
        DF14[(L, h)] = d
print("usable PRIMARY pairs per (lag, horizon)  [rows = lag in 5-min bars, cols = horizon]:")
npairs = pd.DataFrame({f"{h}h": {f"l={L}": len(DF14[(L, h)]) for L in LAGS} for h in DBAND})
print(npairs.to_string())
latest = max((DF14[(L, h)]["t"].max() + pd.Timedelta(minutes=5 * L) + pd.Timedelta(hours=h))
             for L in LAGS for h in DBAND)
print(f"latest label instant anywhere: {latest}   (TRAIN bound {TRAIN_HI})")

# ---------------- QUARTER TABLES FIRST (decay-first), before any pooled number ----------------
QT14 = {}
for L in LAGS:
    for h in DBAND:
        d = DF14[(L, h)]
        for qq in EXPQ:
            dq = d[d["q"] == qq]
            ic, n = sp14(dq["x"].values, dq["f_bp"].values)
            icn, nn = sp14(dq.loc[dq["nov"], "x"].values, dq.loc[dq["nov"], "f_bp"].values, nmin=10)
            QT14[(L, h, qq)] = {"ic": ic, "n": n, "icn": icn, "nn": nn, "pop": n >= POPMIN}

print("\n" + "-" * 112)
print("QUARTER TABLES - PRIMARY sampling, read BEFORE any pooled number (decay-first gate).")
print("   IC = Spearman(x, forward return). The claim predicts NEGATIVE. * = quarter not populated.")
for h in DBAND:
    disp = pd.DataFrame(index=EXPQ)
    for L in LAGS:
        disp[f"l={L}"] = [("nan" if not np.isfinite(QT14[(L, h, q)]["ic"]) else f"{QT14[(L, h, q)]['ic']:+.4f}")
                          + ("" if QT14[(L, h, q)]["pop"] else "*") for q in EXPQ]
    print(f"\n  h = {h}h:")
    print(disp.to_string())

# ---------------- pooled over populated EXPLORE quarters ----------------
POOL14 = {}
for L in LAGS:
    for h in DBAND:
        popq = [q for q in EXPQ if QT14[(L, h, q)]["pop"]]
        d = DF14[(L, h)]
        d = d[d["q"].isin(popq)]
        ic, n = sp14(d["x"].values, d["f_bp"].values)
        icn, nn = sp14(d.loc[d["nov"], "x"].values, d.loc[d["nov"], "f_bp"].values, nmin=10)
        fneg = float(np.mean([QT14[(L, h, q)]["ic"] < 0 for q in popq])) if popq else np.nan
        POOL14[(L, h)] = {"IC": ic, "n": n, "IC_nov": icn, "n_nov": nn, "f_neg": fneg, "n_q": len(popq)}

print("\n" + "-" * 112)
print("POOLED over populated EXPLORE quarters - FULL SWEEP, every lag x every horizon, none selected.")
print("   l=0,1 are DIAGNOSTIC ONLY (D2 did not license acting there). l=2 is D12's operating point.")
pool_disp = pd.DataFrame({f"{h}h": {f"l={L}": POOL14[(L, h)]["IC"] for L in LAGS} for h in DBAND})
print(pool_disp.to_string(float_format=lambda v: f"{v:+.4f}"))
print("\n   same, NON-OVERLAPPING census (step-h grid anchored 00:00 UTC):")
pooln_disp = pd.DataFrame({f"{h}h": {f"l={L}": POOL14[(L, h)]["IC_nov"] for L in LAGS} for h in DBAND})
print(pooln_disp.to_string(float_format=lambda v: f"{v:+.4f}"))
print("\n   share of populated quarters with IC < 0 (f_neg):")
fneg_disp = pd.DataFrame({f"{h}h": {f"l={L}": POOL14[(L, h)]["f_neg"] for L in LAGS} for h in DBAND})
print(fneg_disp.to_string(float_format=lambda v: f"{v:.2f}"))

# ---------------- self-consistency against cell_13 at l = 2 ----------------
print("\n" + "-" * 112)
print("SELF-CONSISTENCY at l=2: this cell must reproduce cell_13's pooled IC (tolerance 0.0005).")
recon_ok = True
for h in DBAND:
    got, exp = POOL14[(L_OP, h)]["IC"], C13_IC[h]
    ok = abs(got - exp) <= 5e-4
    recon_ok &= ok
    print(f"   h={h:>2}h: this cell {got:+.4f}   cell_13 {exp:+.4f}   diff {got - exp:+.5f}   "
          f"{'OK' if ok else 'MISMATCH - DEFECT, report it'}")
assert recon_ok, "cell_14 does not reproduce cell_13 at l=2; one of the two cells is wrong"

# ---------------- retention_1: the cliff statistic ----------------
print("\n" + "-" * 112)
print("RETENTION_1(h) = IC(l=1,h) / IC(l=0,h)  - the cliff statistic named in the rule file.")
print("   Read only where |IC(0,h)| >= 0.02, so the denominator is never near zero.")
RET = {}
for h in DBAND:
    ic0, ic1 = POOL14[(0, h)]["IC"], POOL14[(1, h)]["IC"]
    if np.isfinite(ic0) and abs(ic0) >= ICT and np.isfinite(ic1):
        RET[h] = ic1 / ic0
    else:
        RET[h] = np.nan
    print(f"   h={h:>2}h: IC(0)={ic0:+.4f}  IC(1)={ic1:+.4f}  |drop|={abs(ic0 - ic1):.4f}  "
          f"retention_1={'undefined' if not np.isfinite(RET[h]) else f'{RET[h]:.3f}'}")

# ---------------- PIT lag rule (rule items 2-4), one per band horizon ----------------
print("\n" + "-" * 112)
print("PIT LAG RULE (pre-committed): entering EXPLORE quarter q, choose l*(q,h) = argmin over the")
print("   IMPLEMENTABLE lags {2,3,6,12} of the pooled IC at h on the EXPLORE quarters STRICTLY earlier")
print("   than q. l=0,1 are excluded: a PIT rule may not select a lag D2 did not license.")
print("   The first EXPLORE quarter makes no choice and is EXCLUDED. No default lag is invented.")
IC_PIT = {}
LSTAR = {}
for h in DBAND:
    rows = []
    for i, qq in enumerate(EXPQ):
        if i == 0:
            rows.append({"quarter": qq, "l*": None, "prior IC at l*": np.nan, "n_q": 0,
                         "IC_q at l*": np.nan, "note": "no earlier EXPLORE data - EXCLUDED"})
            continue
        prev = EXPQ[:i]
        prior = {}
        for L in LAGS_IMPL:
            d = DF14[(L, h)]
            prior[L], _ = sp14(d[d["q"].isin(prev)]["x"].values, d[d["q"].isin(prev)]["f_bp"].values)
        fin = {L: v for L, v in prior.items() if np.isfinite(v)}
        lstar = min(fin, key=lambda L: fin[L])
        icq, nq = QT14[(lstar, h, qq)]["ic"], QT14[(lstar, h, qq)]["n"]
        rows.append({"quarter": qq, "l*": lstar, "prior IC at l*": fin[lstar], "n_q": nq,
                     "IC_q at l*": icq,
                     "note": "prior " + " ".join(f"l{L}:{prior[L]:+.3f}" for L in LAGS_IMPL)})
    tab = pd.DataFrame(rows)
    foll = tab.dropna(subset=["l*"])
    w = foll["n_q"].values.astype(float)
    IC_PIT[h] = float(np.sum(w * foll["IC_q at l*"].values) / np.sum(w))
    LSTAR[h] = list(foll["l*"].astype(int))
    nsw = int(sum(LSTAR[h][i] != LSTAR[h][i + 1] for i in range(len(LSTAR[h]) - 1)))
    print(f"\n  h = {h}h:")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"    chosen-l series across quarters 2..{len(EXPQ)}: {LSTAR[h]}  ({nsw} switches)")
    print(f"    >>> IC^PIT({h}h) = RESULT OF FOLLOWING THE MECHANISM = {IC_PIT[h]:+.4f}  <<< THE HEADLINE")

best_cell = min((POOL14[(L, h)]["IC"], L, h) for L in LAGS for h in DBAND if np.isfinite(POOL14[(L, h)]["IC"]))
print(f"\n   CONTEXT, NOT A RESULT - most negative pooled cell anywhere in the sweep: "
      f"IC {best_cell[0]:+.4f} at l={best_cell[1]}, h={best_cell[2]}h")

# ---------------- decay-first gate at (l=2, h=24h) ----------------
popw = [q for q in EXPQ if QT14[(L_OP, 24, q)]["pop"]]
sw = pd.Series({q: QT14[(L_OP, 24, q)]["ic"] for q in popw})
signs14 = "".join("+" if v > 0 else "-" for v in sw.values)
flips14 = int(sum(signs14[i] != signs14[i + 1] for i in range(len(signs14) - 1)))
trend14 = float(stats.spearmanr(np.arange(len(sw)), sw.values).statistic) if len(sw) >= 3 else np.nan
last2 = list(sw.values[-2:])
alternates = flips14 >= 4
decays = (np.isfinite(trend14) and trend14 >= 0.80) and all(v > -ICT for v in last2)
gate_ref = alternates or decays
print("\n" + "-" * 112)
print(f"DECAY-FIRST GATE at the operating point (l={L_OP}, h=24h):")
print("   per-quarter IC: " + "  ".join(f"{q} {v:+.4f}" for q, v in sw.items()))
print(f"   signs {signs14} -> {flips14} sign flips over {len(sw) - 1} transitions  (ALTERNATES if >=4: {alternates})")
print(f"   Spearman(quarter order, IC) = {trend14:+.4f}; two most recent {last2[0]:+.4f}, {last2[1]:+.4f}"
      f"  (MONOTONE DECAY if trend >= +0.80 AND both > {-ICT}: {decays})")
print(f"   GATE REFUTES: {gate_ref}")

# ---------------- CONTEXT: first-bar decomposition (no verdict weight) ----------------
print("\n" + "-" * 112)
print("CONTEXT (explicitly NO verdict weight) - FIRST-BAR DECOMPOSITION.")
print("   Can the 5-min print segment adjacent to the stamp arithmetically account for IC(2,h)?")
r5 = (lP14.reindex(T14 + pd.Timedelta(minutes=5)).values - lP14.reindex(T14).values) * 1e4
ic_r5, n_r5 = sp14(xv14, r5)
var_r5 = float(np.nanvar(r5))
print(f"   Spearman(x, r5 over [t, t+5m]) = {ic_r5:+.4f} on n={n_r5:,}   "
      f"(cell_08 measured -0.034 at this offset)")
for h in DBAND:
    d = DF14[(L_OP, h)]
    vh = float(np.nanvar(d["f_bp"].values))
    print(f"   h={h:>2}h: Var(r5)/Var(fwd) = {var_r5 / vh:.4%}  (i.i.d. expectation {5 / (60 * h):.4%});  "
          f"IC(2,{h}h) = {POOL14[(L_OP, h)]['IC']:+.4f}")

# ---------------- THE PRE-COMMITTED RULE ----------------
band_a = [h for h in DBAND if np.isfinite(IC_PIT[h]) and IC_PIT[h] <= -ICT]
crit_a = len(band_a) >= 3
band_b = [h for h in DBAND if np.isfinite(RET[h]) and RET[h] >= RET_SUP]
crit_b = len(band_b) >= 3
band_c = [h for h in DBAND if np.isfinite(POOL14[(L_OP, h)]["IC"]) and POOL14[(L_OP, h)]["IC"] <= -ICT]
crit_c = len(band_c) >= 3
crit_d = not gate_ref
band_e = [h for h in DBAND if np.isfinite(RET[h]) and RET[h] < RET_REF]
crit_e = len(band_e) >= 2
band_f1 = [h for h in DBAND if all((not np.isfinite(POOL14[(L, h)]["IC"])) or POOL14[(L, h)]["IC"] > -ICT
                                   for L in LAGS_IMPL)]
band_f2 = [h for h in DBAND if np.isfinite(POOL14[(0, h)]["IC"]) and POOL14[(0, h)]["IC"] <= -ICT]
crit_f = (len(band_f1) >= 3) and (len(band_f2) >= 3)

if gate_ref:
    verdict14 = "REFUTED (decay-first gate)"
elif crit_e:
    verdict14 = "REFUTED (e: CLIFF between l=0 and l=1 - the effect is a stamp/print artifact)"
elif crit_f:
    verdict14 = "REFUTED (f: the effect exists ONLY at lags that cannot be traded)"
elif crit_a and crit_b and crit_c and crit_d:
    verdict14 = "SUPPORTED"
else:
    verdict14 = "INCONCLUSIVE"

print("\n" + "=" * 112)
print("PRE-COMMITTED RULE (cell_14_rule.md), band D = {4,8,12,24}h, size floor |IC| = 0.02")
print(f"  (a) IC^PIT(h) <= {-ICT} at >= 3 of 4 band horizons: {crit_a}   [THE HEADLINE]")
print(f"      " + "  ".join(f"{h}h {IC_PIT[h]:+.4f}" for h in DBAND) + f"   -> qualify: {[f'{h}h' for h in band_a]}")
print(f"  (b) NO CLIFF - retention_1 >= {RET_SUP} at >= 3 of 4: {crit_b}   "
      f"({ {f'{h}h': (None if not np.isfinite(RET[h]) else round(RET[h], 3)) for h in DBAND} })")
print(f"  (c) OPERATING POINT - IC(l=2,h) <= {-ICT} at >= 3 of 4: {crit_c}   (qualify: {[f'{h}h' for h in band_c]})")
print(f"  (d) decay-first gate passes: {crit_d}")
print(f"  (e) REFUTE - retention_1 < {RET_REF} at >= 2 of 4: {crit_e}   (horizons: {[f'{h}h' for h in band_e]})")
print(f"  (f) REFUTE - no implementable lag clears {-ICT} at >=3 of 4 ({len(band_f1)}) WHILE l=0 does at >=3 "
      f"({len(band_f2)}): {crit_f}")
print(f"\n  VERDICT ON D13: {verdict14}")
print("=" * 112)
print("CAVEAT carried from D3/cell_09 (INCONCLUSIVE): returns are TRADE PRINTS, not mids - no BTC quote")
print("   exists on disk inside TRAIN. This cell is the tighter test D3 deferred to: bounce acts at lag 1")
print("   and cell_09 found 5-min reversal at lag 2, so if either drove D12's IC, walking the entry")
print("   forward would destroy it. What this cell CANNOT do is recover a mid that does not exist.")
print("=" * 112)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, axes = plt.subplots(3, 1, figsize=(12.0, 13.5), gridspec_kw={"height_ratios": [1.1, 1.0, 0.85]})

ax = axes[0]
xs = np.arange(len(LAGS))
for i, h in enumerate(DBAND):
    ax.plot(xs, [POOL14[(L, h)]["IC"] for L in LAGS], "o-", ms=5, lw=1.6, color=PAL[i * 2],
            label=f"h = {h}h   (IC$^{{PIT}}$ {IC_PIT[h]:+.4f}, retention$_1$ "
                  f"{'n/a' if not np.isfinite(RET[h]) else f'{RET[h]:.2f}'})")
ax.axvspan(-0.35, 1.35, color="#d9d8d4", alpha=0.55, lw=0)
ax.text(-0.30, ax.get_ylim()[1], " l=0,1 DIAGNOSTIC ONLY\n (D2 licensed 2 bars)", fontsize=7.5,
        va="top", color=GRAY)
ax.axvline(LAGS.index(L_OP), color="black", lw=1.2, ls="--")
ax.text(LAGS.index(L_OP) + 0.06, ax.get_ylim()[0], " D12's operating point", fontsize=7.5, color="black")
ax.axhline(0, color=GRAY, lw=0.8)
ax.axhline(-ICT, color=GRAY, ls=":", lw=0.9)
ax.set_xticks(xs); ax.set_xticklabels([f"l={L}\n({5 * L} min)" for L in LAGS], fontsize=8)
ax.set_ylabel("pooled Spearman IC(x, forward return)")
ax.set_title(f"D13 {verdict14.split(' (')[0]}: no cliff when the entry steps over the stamp's own print - "
             f"the IC decays gently and monotonically over a full hour of delay", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="best")

ax = axes[1]
xq = np.arange(len(EXPQ))
nL = len(LAGS)
for i, L in enumerate(LAGS):
    vals = [QT14[(L, 24, q)]["ic"] for q in EXPQ]
    pop = [QT14[(L, 24, q)]["pop"] for q in EXPQ]
    cols = [(PAL[i % len(PAL)] if p else "#d9d8d4") for p in pop]
    ax.bar(xq + (i - (nL - 1) / 2) * 0.14, np.nan_to_num(vals), width=0.14, color=cols)
ax.axhline(0, color=GRAY, lw=0.8); ax.axhline(-ICT, color=GRAY, ls=":", lw=0.9)
ax.set_xticks(xq); ax.set_xticklabels(EXPQ, fontsize=9)
ax.set_ylabel("Spearman IC at h = 24h")
ax.set_title(f"Quarter by quarter at h=24h, read before pooling - the lag profile holds inside every era "
             f"(signs {signs14}, {flips14} flips, trend {trend14:+.2f})", loc="left", fontsize=10)
ax.legend(handles=[Patch(color=PAL[i % len(PAL)], label=f"l={L}") for i, L in enumerate(LAGS)],
          frameon=False, fontsize=8, ncol=6, loc="best")

ax = axes[2]
xb = np.arange(len(DBAND))
rv = [RET[h] if np.isfinite(RET[h]) else 0.0 for h in DBAND]
ax.bar(xb, rv, width=0.5, color=[PAL[i * 2] for i in range(len(DBAND))])
ax.axhline(RET_SUP, color=GRAY, ls="--", lw=1.1)
ax.axhline(RET_REF, color=DIV[0] if isinstance(DIV, (list, tuple)) else GRAY, ls="-", lw=1.4)
ax.text(len(DBAND) - 0.45, RET_SUP, f" SUPPORTED needs >= {RET_SUP}", fontsize=7.5, va="bottom", color=GRAY)
ax.text(len(DBAND) - 0.45, RET_REF, f" CLIFF (REFUTED) below {RET_REF}", fontsize=7.5, va="top", color=GRAY)
ax.axhline(1.0, color=GRAY, lw=0.7, ls=":")
for i, h in enumerate(DBAND):
    ax.text(i, rv[i] + 0.02, f"{rv[i]:.2f}", ha="center", fontsize=9)
ax.set_xticks(xb); ax.set_xticklabels([f"{h}h" for h in DBAND], fontsize=9)
ax.set_ylabel("retention$_1$ = IC(l=1) / IC(l=0)")
ax.set_title(f"The cliff statistic: stepping over the print next to the stamp RETAINS "
             f"{min(rv):.0%}-{min(1.0, max(rv)):.0%} of the IC, i.e. costs only {1 - min(1.0, max(rv)):.0%}-"
             f"{1 - min(rv):.0%} of it  "
             f"(context: Spearman(x, that 5-min print) = {ic_r5:+.3f}, "
             f"{var_r5 / float(np.nanvar(DF14[(L_OP, 24)]['f_bp'].values)):.2%} of 24h variance)",
            loc="left", fontsize=9.5)

fig.tight_layout()
p14 = cellplot(fig, 14, "d13_execution_lag_sweep")
print("\nplot ->", p14)
