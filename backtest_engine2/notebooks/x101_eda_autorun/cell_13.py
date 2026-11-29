# ---------------------------------------------------------------------------------------------
# Cell 13 - EDA H2/D12: THE EFFECT ROW. Does lagged x have a NEGATIVE Spearman IC with the
# forward BTCUSDT-perp return at h in {4,8,12,24}h?
#
# Rule pre-committed in cell_13_rule.md. That file was written in an EARLIER invocation of this
# assignment which was killed by a usage limit BEFORE it read any data (no cell_13.py, no plot,
# no ACCESS_LOG row existed). Nothing was measured and nothing was seen, so the rule stands and is
# reused VERBATIM here - no threshold, horizon, PIT rule or branch was rewritten. Do not edit it.
#
# TEST : Spearman rank IC of x(t) = log R(t) - log R(t-24h) against fwd_h(t) = log P(t_e+h) - log P(t_e),
#        t_e = t + 10 min (D2/cell_08's 2-bar execution lag, FIXED here; D13 sweeps it).
#        EXPLORE slice ONLY (x101_SPLITS: Q1+Q3), 24h start-of-quarter embargo, per-horizon purge
#        at each quarter end. Quarter table read BEFORE any pooled number (decay-first).
#        Two samplings: PRIMARY (every 5-min stamp, overlapping) and NON-OVERLAPPING (step-h grid
#        anchored 00:00 UTC). No p-value / CI is claimed from the primary sampling; inference is
#        deferred to D14 by the rule file.
# PRICE: Binance USD-M BTCUSDT PERP 5-min klines, `close` = TRADE PRINT (not bid/ask/mid/indicative),
#        knowable at close_time. P(u) = close of the bar ending at u. There is NO BTC quote on disk
#        inside TRAIN (cell_03), so this is a print-to-print return; D3/cell_09's straddle is a caveat.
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

HGRID = [1, 2, 4, 8, 12, 24]          # full sweep; 1h and 2h are census OUTSIDE the claim
DBAND = [4, 8, 12, 24]                # D: the claim's own band, the only horizons that decide
LAG_BARS = 2                          # handed down by D2/cell_08. FIXED here, swept by D13.
LAG = pd.Timedelta(minutes=5 * LAG_BARS)
LOOK = pd.Timedelta(hours=24)         # the claim's own lookback. NOT swept here (D10 sweeps L).
NBACK = 288                           # 24h / 5min, on the regular grid
POPMIN = 2000                         # "populated" = >= 2000 usable pairs at that h, PRIMARY sampling
ICT = 0.02                            # the size floor, both directions
FNEG_T = 0.75                         # quarter-consistency floor
FEE_LO, FEE_HI = 8.0, 10.0            # cell_03: Binance perp taker fee band, bp ROUND TRIP
EXPECTED_Q = ["2020Q3", "2021Q1", "2021Q3", "2022Q1", "2022Q3", "2023Q1"]


def naive_utc13(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def sp13(a, b, nmin=30):
    """Spearman rank IC and n. NaN where undefined."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < nmin or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


print("=" * 108)
print("CELL 13 - H2/D12 THE EFFECT ROW: Spearman IC of lagged x vs the forward perp return")
print("   x(t) = log R(t) - log R(t-24h);  entry t_e = t + 10 min;  EXPLORE slice only.")
print("=" * 108)

# ---------------- load R (TRAIN slice at read) ----------------
m13 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RCOL])
m13["t"] = naive_utc13(m13["t"])
m13 = m13[(m13["t"] >= TRAIN_LO) & (m13["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m13.index.max() <= TRAIN_HI, m13.index.max()
on_grid = (m13.index.second == 0) & (m13.index.minute % 5 == 0) & (m13.index.microsecond == 0)
m13 = m13[on_grid]
R13 = m13[RCOL].where(m13[RCOL] > 0)
gridR = pd.date_range(R13.index.min(), R13.index.max(), freq="5min")
Rg = R13.reindex(gridR)                       # gaps stay NaN: never bridged, never interpolated
lR13 = np.log(Rg)
x13 = lR13 - lR13.shift(NBACK)                # exactly 24h on the regular grid; NaN if either end missing
print(f"R: {R13.index.min()} -> {R13.index.max()}, {int(R13.notna().sum()):,} usable 5-min stamps "
      f"on a {len(gridR):,}-stamp regular grid")
print(f"x = dlog R over 24h: {int(np.isfinite(x13).sum()):,} usable stamps "
      f"({len(gridR) - int(np.isfinite(x13).sum()):,} dropped for a missing endpoint, never bridged)")

# ---------------- load perp prices (TRAIN slice at read) ----------------
k13 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet"),
                      columns=["t", "t_close", "close"])
k13["t"] = naive_utc13(k13["t"]); k13["t_close"] = naive_utc13(k13["t_close"])
k13 = k13[(k13["t"] >= TRAIN_LO) & (k13["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo13 = float((k13["t_close"] - k13["t"] == pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).mean())
assert geo13 > 0.9999, geo13
k13["end"] = k13["t"] + pd.Timedelta(minutes=5)          # instant u at which close = P(u)
P13 = k13.set_index("end")["close"].astype(float)
assert len(pd.date_range(P13.index.min(), P13.index.max(), freq="5min")) == len(P13), "missing 5m perp bars"
lP13 = np.log(P13)
print(f"perp 5m TRADE PRINTS: bar ends {P13.index.min()} -> {P13.index.max()}, {len(P13):,} bars, "
      f"geometry {geo13:.6f}, 0 missing")

# ---------------- EXPLORE sample: embargo now, purge per horizon ----------------
t_all = x13.dropna().index
qn_all = t_all.year * 4 + t_all.quarter - 1
is_exp = (qn_all % 2) == 0
qper_all = t_all.to_period("Q")
emb = t_all >= (qper_all.start_time + pd.Timedelta(hours=24))
T13 = t_all[is_exp & emb]
TQ13 = T13.to_period("Q")
TQS = TQ13.astype(str)
EXPQ = sorted(set(TQS))
print(f"\nEXPLORE stamps after the 24h embargo (before the per-horizon purge): {len(T13):,} in "
      f"{len(EXPQ)} quarters: " + ", ".join(f"{q} {int((TQS == q).sum()):,}" for q in EXPQ))
assert EXPQ == EXPECTED_Q, EXPQ

te13 = T13 + LAG                                          # entry instant
lim13 = np.minimum(TQ13.end_time.values, np.datetime64(TRAIN_HI))
xv = x13.reindex(T13).values
trail = lP13.reindex(T13).values - lP13.reindex(T13 - LOOK).values     # trailing 24h return, D7 context

DF13 = {}
for h in HGRID:
    lab_end = te13 + pd.Timedelta(hours=h)
    purge = lab_end.values <= lim13
    f = (lP13.reindex(lab_end).values - lP13.reindex(te13).values) * 1e4     # bp
    ok = purge & np.isfinite(f) & np.isfinite(xv)
    d = pd.DataFrame({"t": T13[ok], "q": TQS[ok], "x": xv[ok], "f_bp": f[ok], "trail": trail[ok]})
    d["nov"] = (d["t"].dt.minute == 0) & (d["t"].dt.second == 0) & (d["t"].dt.hour % h == 0)
    assert (lab_end[ok] <= TRAIN_HI).all(), f"h={h}: a label reaches past the TRAIN bound"
    DF13[h] = d
    print(f"  h={h:>2}h: {int(ok.sum()):,} usable PRIMARY pairs "
          f"({int((~purge).sum()):,} lost to the quarter-end/TRAIN purge); "
          f"{int(d['nov'].sum()):,} non-overlapping")

assert max(DF13[h]["t"].max() for h in HGRID) <= TRAIN_HI
print(f"  latest label instant anywhere: {max((DF13[h]['t'].max() + LAG + pd.Timedelta(hours=h)) for h in HGRID)}"
      f"  (TRAIN bound {TRAIN_HI})")

# ---------------- QUARTER TABLE FIRST (decay-first), both samplings ----------------
qrows = []
for qq in EXPQ:
    row = {"quarter": qq}
    for h in HGRID:
        d = DF13[h]; dq = d[d["q"] == qq]
        ic, n = sp13(dq["x"].values, dq["f_bp"].values)
        icn, nn = sp13(dq.loc[dq["nov"], "x"].values, dq.loc[dq["nov"], "f_bp"].values, nmin=10)
        row[f"ic_{h}"] = ic; row[f"n_{h}"] = n
        row[f"icn_{h}"] = icn; row[f"nn_{h}"] = nn
        row[f"pop_{h}"] = n >= POPMIN
    qrows.append(row)
QT13 = pd.DataFrame(qrows).set_index("quarter")

print("\n" + "-" * 108)
print("QUARTER TABLE - PRIMARY sampling, read BEFORE any pooled number (decay-first gate).")
print("   IC = Spearman(x, forward return). The claim predicts NEGATIVE. * = quarter not populated at that h.")
disp13 = pd.DataFrame(index=QT13.index)
for h in HGRID:
    disp13[f"IC_{h}h"] = [("nan" if not np.isfinite(v) else f"{v:+.4f}") + ("" if p else "*")
                          for v, p in zip(QT13[f"ic_{h}"], QT13[f"pop_{h}"])]
disp13["n_24h"] = QT13["n_24"]
print(disp13.to_string())

print("\nSAME QUARTERS - NON-OVERLAPPING sampling (step-h grid anchored 00:00 UTC):")
dispn = pd.DataFrame(index=QT13.index)
for h in HGRID:
    dispn[f"IC_{h}h"] = [("nan" if not np.isfinite(v) else f"{v:+.4f}") for v in QT13[f"icn_{h}"]]
    dispn[f"n_{h}h"] = QT13[f"nn_{h}"]
print(dispn.to_string())

# ---------------- pooled over populated EXPLORE quarters ----------------
POOL13 = {}
for h in HGRID:
    popq = list(QT13.index[QT13[f"pop_{h}"]])
    d = DF13[h][DF13[h]["q"].isin(popq)]
    ic, n = sp13(d["x"].values, d["f_bp"].values)
    icn, nn = sp13(d.loc[d["nov"], "x"].values, d.loc[d["nov"], "f_bp"].values, nmin=10)
    ict, _ = sp13(d["trail"].values, d["f_bp"].values)               # D7 comparison, NOT a control here
    bet = -np.sign(d["x"].values)
    live = (d["x"].values != 0) & (d["f_bp"].values != 0)
    acc = float((bet[live] * np.sign(d["f_bp"].values[live]) > 0).mean())
    fneg = float((QT13.loc[popq, f"ic_{h}"] < 0).mean())
    POOL13[h] = {"IC": ic, "n": n, "IC_nov": icn, "n_nov": nn, "IC_trail": ict,
                 "sign_acc": acc, "f_neg": fneg, "n_q": len(popq)}
PT13 = pd.DataFrame(POOL13).T
PT13.index.name = "h (hours)"

print("\n" + "-" * 108)
print("POOLED over populated EXPLORE quarters - FULL SWEEP, every horizon, none selected.")
print("   IC_trail = the SAME forward returns against the TRAILING 24h perp return (D7's comparison,")
print("   printed side by side; it is NOT a control in this cell - D7 does the residualisation).")
print(PT13[["IC", "n", "IC_nov", "n_nov", "sign_acc", "f_neg", "IC_trail", "n_q"]].to_string(
    float_format=lambda v: f"{v:+.4f}"))
print("   (no p-value or CI is claimed from the PRIMARY sampling: labels overlap. Inference -> D14.)")

# ---------------- PIT horizon selection (rule items 2-4) ----------------
print("\n" + "-" * 108)
print("PIT HORIZON RULE (pre-committed): entering EXPLORE quarter q, choose h*(q) = argmin over")
print("   {1,2,4,8,12,24}h of the pooled IC on the EXPLORE quarters STRICTLY EARLIER than q.")
print("   The first EXPLORE quarter has no earlier data, makes no choice, and is EXCLUDED.")
pit_rows = []
for i, qq in enumerate(EXPQ):
    if i == 0:
        pit_rows.append({"quarter": qq, "h*": None, "prior IC at h*": np.nan,
                         "n_q": 0, "IC_q at h*": np.nan, "note": "no earlier EXPLORE data - EXCLUDED"})
        continue
    prev = EXPQ[:i]
    prior = {}
    for h in HGRID:
        d = DF13[h][DF13[h]["q"].isin(prev)]
        prior[h], _ = sp13(d["x"].values, d["f_bp"].values)
    fin = {h: v for h, v in prior.items() if np.isfinite(v)}
    hstar = min(fin, key=lambda h: fin[h])                      # most NEGATIVE wins
    dq = DF13[hstar][DF13[hstar]["q"] == qq]
    icq, nq = sp13(dq["x"].values, dq["f_bp"].values)
    pit_rows.append({"quarter": qq, "h*": hstar, "prior IC at h*": fin[hstar],
                     "n_q": nq, "IC_q at h*": icq,
                     "note": "prior sweep " + " ".join(f"{h}h:{prior[h]:+.3f}" for h in HGRID)})
PIT13 = pd.DataFrame(pit_rows)
print(PIT13.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

foll = PIT13.dropna(subset=["h*"])
w = foll["n_q"].values.astype(float)
IC_PIT = float(np.sum(w * foll["IC_q at h*"].values) / np.sum(w))
hstar_series = list(foll["h*"].astype(int))
n_switch = int(sum(hstar_series[i] != hstar_series[i + 1] for i in range(len(hstar_series) - 1)))
print(f"\n   CHOSEN-h SERIES across quarters 2..{len(EXPQ)}: {hstar_series}  ({n_switch} switches)")
print(f"   >>> IC^PIT = THE RESULT OF FOLLOWING THE MECHANISM = {IC_PIT:+.4f}  "
      f"(n-weighted over {len(foll)} quarters, each at its OWN h*)  <<< THE HEADLINE")

best_h = min(HGRID, key=lambda h: POOL13[h]["IC"] if np.isfinite(POOL13[h]["IC"]) else np.inf)
best_cellv = np.nanmin([QT13.loc[q, f"ic_{h}"] for q in EXPQ for h in HGRID])
print(f"   CONTEXT, NOT A RESULT - best pooled horizon in the sweep: h={best_h}h, IC {POOL13[best_h]['IC']:+.4f}")
print(f"   CONTEXT, NOT A RESULT - most negative single quarter x horizon cell anywhere: {best_cellv:+.4f}")

# ---------------- decay-first gate, at the most negative horizon in D ----------------
h_worst = min(DBAND, key=lambda h: POOL13[h]["IC"] if np.isfinite(POOL13[h]["IC"]) else np.inf)
popw = list(QT13.index[QT13[f"pop_{h_worst}"]])
sw = QT13.loc[popw, f"ic_{h_worst}"]
signs13 = "".join("+" if v > 0 else "-" for v in sw.values)
flips13 = int(sum(signs13[i] != signs13[i + 1] for i in range(len(signs13) - 1)))
trend13 = float(stats.spearmanr(np.arange(len(sw)), sw.values).statistic) if len(sw) >= 3 else np.nan
last2 = list(sw.values[-2:])
alternates = flips13 >= 4
decays = (np.isfinite(trend13) and trend13 >= 0.80) and all(v > -ICT for v in last2)
gate_ref = alternates or decays
print("\n" + "-" * 108)
print(f"DECAY-FIRST GATE at h = {h_worst}h (the most negative pooled IC in the band D):")
print(f"   per-quarter IC: " + "  ".join(f"{q} {v:+.4f}" for q, v in sw.items()))
print(f"   signs {signs13}  ->  {flips13} sign flips over {len(sw) - 1} transitions   (ALTERNATES if >= 4: {alternates})")
print(f"   Spearman(quarter order, IC) = {trend13:+.4f}; two most recent populated quarters "
      f"{last2[0]:+.4f}, {last2[1]:+.4f}   (MONOTONE DECAY if trend >= +0.80 AND both > {-ICT}: {decays})")
print(f"   GATE REFUTES: {gate_ref}")

# ---------------- context: shape + cost sanity ----------------
print("\n" + "-" * 108)
print("CONTEXT (explicitly NO verdict weight)")
QUINT = {}
for h in DBAND:
    popq = list(QT13.index[QT13[f"pop_{h}"]])
    d = DF13[h][DF13[h]["q"].isin(popq)].copy()
    d["qx"] = pd.qcut(d["x"], 5, labels=[1, 2, 3, 4, 5])
    g = d.groupby("qx", observed=True).agg(n=("f_bp", "size"), x_med=("x", "median"),
                                           f_mean_bp=("f_bp", "mean"), f_med_bp=("f_bp", "median"))
    QUINT[h] = g
    tmb = float(g.loc[5, "f_mean_bp"] - g.loc[1, "f_mean_bp"])
    print(f"\n  mean forward return by x quintile, h = {h}h (D15 tests this properly):")
    print(g.to_string(float_format=lambda v: f"{v:+.4f}"))
    print(f"    top-minus-bottom quintile: {tmb:+.2f} bp   |  taker fee {FEE_LO:.0f}-{FEE_HI:.0f} bp ROUND TRIP "
          f"(cell_03) -> |edge| / fee_lo = {abs(tmb) / FEE_LO:.2f}x  "
          f"{'SAME ORDER as the round trip' if abs(tmb) >= FEE_LO else 'BELOW the round trip before any spread or funding'}")
TMB = {h: float(QUINT[h].loc[5, "f_mean_bp"] - QUINT[h].loc[1, "f_mean_bp"]) for h in DBAND}

# ---------------- THE PRE-COMMITTED RULE ----------------
crit_a = np.isfinite(IC_PIT) and IC_PIT <= -ICT
band_b = [h for h in DBAND if np.isfinite(POOL13[h]["IC"]) and POOL13[h]["IC"] <= -ICT]
crit_b = len(band_b) >= 3
crit_c = all(POOL13[h]["f_neg"] >= FNEG_T for h in band_b) if band_b else False
crit_d = not gate_ref
crit_e = max(abs(POOL13[h]["IC"]) for h in DBAND if np.isfinite(POOL13[h]["IC"])) < ICT
band_f = [h for h in DBAND if np.isfinite(POOL13[h]["IC"]) and POOL13[h]["IC"] >= +ICT]
crit_f = len(band_f) >= 2

if gate_ref:
    verdict13 = "REFUTED (decay-first gate)"
elif crit_e:
    verdict13 = "REFUTED (e: no effect of the claimed size anywhere in the band)"
elif crit_f:
    verdict13 = "REFUTED (f: the effect is present with the OPPOSITE sign)"
elif crit_a and crit_b and crit_c and crit_d:
    verdict13 = "SUPPORTED"
else:
    verdict13 = "INCONCLUSIVE"

print("\n" + "=" * 108)
print("PRE-COMMITTED RULE (cell_13_rule.md), D = {4,8,12,24}h, size floor |IC| = 0.02")
print(f"  (a) IC^PIT = {IC_PIT:+.4f}  <= {-ICT}: {crit_a}          [THE HEADLINE]")
print(f"  (b) IC_h <= {-ICT} at >= 3 of 4 horizons in D: {crit_b}   (horizons that qualify: "
      f"{[f'{h}h' for h in band_b] if band_b else 'none'})")
print(f"  (c) f_neg >= {FNEG_T} at EVERY qualifying horizon: {crit_c}   "
      f"({ {f'{h}h': round(POOL13[h]['f_neg'], 2) for h in band_b} if band_b else 'n/a - no qualifying horizon'})")
print(f"  (d) decay-first gate passes: {crit_d}")
print(f"  (e) REFUTE - max|IC_h| over D = {max(abs(POOL13[h]['IC']) for h in DBAND):.4f} < {ICT}: {crit_e}")
print(f"  (f) REFUTE - IC_h >= {+ICT} at >= 2 of 4 horizons in D: {crit_f}   (horizons: "
      f"{[f'{h}h' for h in band_f] if band_f else 'none'})")
print(f"\n  pooled IC by horizon in D: " + "  ".join(f"{h}h {POOL13[h]['IC']:+.4f}" for h in DBAND))
print(f"\n  VERDICT ON D12: {verdict13}")
print("=" * 108)
print("CAVEAT carried from D3/cell_09 (INCONCLUSIVE): the forward return is a TRADE PRINT return, not a")
print("   mid return - no BTC quote exists on disk inside TRAIN. The worst-case Roll bounce share of a 4h")
print("   return's variance is 0.67% pooled but exceeds 1% in 2 of 6 quarters on the 1h sampling. D13's")
print("   execution-lag sweep is the tighter test of whether anything here is a print artifact.")
print("=" * 108)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, axes = plt.subplots(3, 1, figsize=(12.0, 13.5), gridspec_kw={"height_ratios": [1.15, 0.95, 0.95]})

ax = axes[0]
xq = np.arange(len(EXPQ))
nb = len(DBAND)
for i, h in enumerate(DBAND):
    vals = QT13[f"ic_{h}"].values
    pop = QT13[f"pop_{h}"].values
    cols = [PAL[i * 2] if p else "#d9d8d4" for p in pop]
    ax.bar(xq + (i - (nb - 1) / 2) * 0.20, np.nan_to_num(vals), width=0.20, color=cols)
ax.axhline(0, color=GRAY, lw=0.8)
for thr in (ICT, -ICT):
    ax.axhline(thr, color=GRAY, ls=":", lw=0.9)
ax.text(len(EXPQ) - 0.45, -ICT, f" claim needs IC <= {-ICT}", fontsize=7, va="top", color=GRAY)
ax.set_xticks(xq); ax.set_xticklabels(EXPQ, fontsize=9)
ax.set_ylabel("Spearman IC(x, forward return)")
hnd = [Patch(color=PAL[i * 2], label=f"h = {h}h (pooled {POOL13[h]['IC']:+.4f}, {POOL13[h]['f_neg']:.0%} of quarters < 0)")
       for i, h in enumerate(DBAND)]
hnd.append(Patch(color="#d9d8d4", label="grey = quarter not populated at that h"))
ax.set_title(f"D12 {verdict13.split(' (')[0]}: quarter by quarter, before pooling - the claim needs a "
             f"NEGATIVE IC in every panel below the dotted line", loc="left", fontsize=11)
ax.legend(handles=hnd, frameon=False, fontsize=8, loc="best")

ax = axes[1]
hh = np.arange(len(HGRID))
ax.bar(hh - 0.20, [POOL13[h]["IC"] for h in HGRID], width=0.20, color=PAL[0], label="pooled IC (PRIMARY, overlapping)")
ax.bar(hh, [POOL13[h]["IC_nov"] for h in HGRID], width=0.20, color=PAL[4], label="pooled IC (NON-OVERLAPPING)")
ax.bar(hh + 0.20, [POOL13[h]["IC_trail"] for h in HGRID], width=0.20, color=PAL[6],
       label="IC of the TRAILING 24h return instead (D7's comparison)")
ax.axhline(0, color=GRAY, lw=0.8)
for thr in (ICT, -ICT):
    ax.axhline(thr, color=GRAY, ls=":", lw=0.9)
ax.axhline(IC_PIT, color="black", ls="-", lw=1.6)
ax.text(len(HGRID) - 0.6, IC_PIT, f" IC$^{{PIT}}$ = {IC_PIT:+.4f}  (the headline: what FOLLOWING the rule gives)",
        fontsize=8, va="bottom", ha="right")
ax.set_xticks(hh)
ax.set_xticklabels([f"{h}h" + ("\n[census]" if h not in DBAND else "\n[in band D]") for h in HGRID], fontsize=8)
ax.set_ylabel("pooled Spearman IC")
ax.set_title(f"Full sweep, every horizon reported and none selected; chosen-h series under the PIT rule "
             f"{hstar_series} ({n_switch} switches)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
for i, h in enumerate(DBAND):
    g = QUINT[h]
    ax.plot([1, 2, 3, 4, 5], g["f_mean_bp"].values, "o-", ms=4, lw=1.3, color=PAL[i * 2],
            label=f"h = {h}h (top-minus-bottom {TMB[h]:+.1f} bp)")
ax.axhline(0, color=GRAY, lw=0.8)
ax.axhspan(-FEE_HI / 2, FEE_HI / 2, color="#d9d8d4", alpha=0.55, lw=0)
ax.text(1.02, FEE_HI / 2, f"grey band = half the {FEE_LO:.0f}-{FEE_HI:.0f} bp round-trip taker fee (cell_03)",
        fontsize=7, va="bottom", color=GRAY)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(["Q1 (R fell most)", "Q2", "Q3", "Q4", "Q5 (R rose most)"], fontsize=8)
ax.set_ylabel("mean FORWARD return (bp)")
_worstq = max(abs(v) for v in TMB.values())
ax.set_title(f"Cost sanity (context; D22 is the real row): the largest top-minus-bottom quintile spread "
             f"anywhere is {_worstq:.1f} bp against an {FEE_LO:.0f}-{FEE_HI:.0f} bp round trip", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p13 = cellplot(fig, 13, "d12_effect_row_forward_ic")
print("\nplot ->", p13)
