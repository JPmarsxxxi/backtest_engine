# ---------------------------------------------------------------------------------------------
# Cell 12 — EDA H2/D5: are the accounts that move R the TOP TRADERS?
# Rule pre-committed in cell_12_rule.md (written before this file existed). Do not edit that file.
#
# TEST : R^2 of a univariate OLS (with intercept) of x_k on y_k, where
#          x_k = dlog R   (R   = count_long_short_ratio,            ALL accounts, counted in ACCOUNTS)
#          y_k = dlog T_c (T_c = count_toptrader_long_short_ratio,  TOP traders, counted in ACCOUNTS)
#        over the SAME trailing window k. For a univariate OLS, R^2 = squared Pearson correlation.
#        Non-overlapping pairs anchored 00:00 UTC, k in {5m,1h,4h,24h}; DECISION AT 1h ALONE
#        (fixed in PLAN.md's D5 row before the rule file). Quarters FIRST (decay-first), then pooled.
#        Rank twin = squared Spearman, a pre-committed guard against heavy tails.
#        Descriptive slice: all TRAIN where BOTH legs exist (x101_SPLITS rule 5). NO forward return.
# BIAS  : top traders are INSIDE R's own account population, which pushes R and T_c together by
#         construction -> the test is biased TOWARD refutation. A low R^2 is conservative evidence.
# SCOPE : T_c is blank across most of 2022 at SOURCE (cell_05), so this runs on the G hours, which
#         cell_04 showed are a STATE-BIASED sample (C19). Verdict carries that scope caveat.
# PRICE : no price column is read. The metrics file's o/h/l/c/v/n/tbv are NOT touched (cell_08 trap:
#         its `c` = P(t+5m), a 5-min look-ahead). No kline file is opened by this cell.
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
TC = "count_toptrader_long_short_ratio"
TS = "sum_toptrader_long_short_ratio"

KS = {"5m": pd.Timedelta(minutes=5), "1h": pd.Timedelta(hours=1),
      "4h": pd.Timedelta(hours=4), "24h": pd.Timedelta(hours=24)}
FREQ = {"5m": "5min", "1h": "1h", "4h": "4h", "24h": "24h"}
DEC = "1h"                                   # fixed in PLAN.md BEFORE cell_12_rule.md
POPMIN = {"5m": 3000, "1h": 300, "4h": 75, "24h": 30}
LO_T, HI_T, F_LO, F_HI = 0.10, 0.35, 0.75, 0.50


def naive_utc12(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def r2_pair(a, b):
    """R^2 of the univariate OLS of a on b (== squared Pearson r), the rank twin (squared Spearman),
    and both slopes. Returns NaN where undefined (n<10 or a constant leg)."""
    if len(a) < 10 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = float(stats.pearsonr(a, b).statistic)
    rs = float(stats.spearmanr(a, b).statistic)
    beta_xy = float(np.cov(a, b, ddof=1)[0, 1] / np.var(b, ddof=1))   # x ~ y
    beta_yx = float(np.cov(a, b, ddof=1)[0, 1] / np.var(a, ddof=1))   # y ~ x
    return r * r, rs * rs, beta_xy, beta_yx


print("=" * 100)
print("CELL 12 — H2/D5: are the accounts that move R the TOP TRADERS?")
print("   R^2 of dlog R on dlog T_c (both counted in ACCOUNTS). Descriptive, all TRAIN; no forward return.")
print("=" * 100)

# ---------------- load (TRAIN slice at read) ----------------
m12 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                      columns=["t", RCOL, TC, TS])
m12["t"] = naive_utc12(m12["t"])
m12 = m12[(m12["t"] >= TRAIN_LO) & (m12["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m12.index.max() <= TRAIN_HI, m12.index.max()
on_grid = (m12.index.second == 0) & (m12.index.minute % 5 == 0) & (m12.index.microsecond == 0)
m12 = m12[on_grid]

R12 = m12[RCOL].where(m12[RCOL] > 0).dropna()
TC12 = m12[TC].where(m12[TC] > 0).dropna()
TS12 = m12[TS].where(m12[TS] > 0).dropna()
print(f"R   : {R12.index.min()} -> {R12.index.max()}, {len(R12):,} usable 5-min stamps")
print(f"T_c : {TC12.index.min()} -> {TC12.index.max()}, {len(TC12):,} usable 5-min stamps "
      f"({len(TC12)/len(R12):.2%} of R's)")
print(f"T_s : {len(TS12):,} usable 5-min stamps  [context only]")

lR12, lTC12, lTS12 = np.log(R12), np.log(TC12), np.log(TS12)

# ---------------- CONTEXT: is T_c a distinct series from T_s? (no verdict weight) ----------------
both = TC12.index.intersection(TS12.index)
eq_share = float(np.isclose(TC12.reindex(both).values, TS12.reindex(both).values, rtol=1e-12).mean())
lvl_p = float(stats.pearsonr(TC12.reindex(both), TS12.reindex(both)).statistic)
lvl_s = float(stats.spearmanr(TC12.reindex(both), TS12.reindex(both)).statistic)
print(f"\nCONTEXT — is T_c the same column as T_s?  overlap {len(both):,} stamps; "
      f"numerically equal on {eq_share:.4%}; level Pearson {lvl_p:+.4f}, Spearman {lvl_s:+.4f}")

# ---------------- build non-overlapping pairs per k ----------------
g0 = R12.index.min().ceil("D")
PAIRS12 = {}
for lab, dt in KS.items():
    grid = pd.date_range(g0, TRAIN_HI.floor("h"), freq=FREQ[lab])
    lag = grid - dt
    x = lR12.reindex(grid).values - lR12.reindex(lag).values
    y = lTC12.reindex(grid).values - lTC12.reindex(lag).values
    ys = lTS12.reindex(grid).values - lTS12.reindex(lag).values
    ok = np.isfinite(x) & np.isfinite(y)
    df = pd.DataFrame({"t": grid[ok], "x": x[ok], "y": y[ok], "ys": ys[ok]})
    df["q"] = df["t"].dt.to_period("Q").astype(str)
    assert df["t"].max() <= TRAIN_HI
    PAIRS12[lab] = df
    zx = float((df["x"] == 0).mean()); zy = float((df["y"] == 0).mean())
    print(f"k={lab:>3}: {ok.sum():,} of {len(grid):,} grid pairs usable (BOTH legs present; "
          f"dropped, never bridged: {len(grid)-ok.sum():,}) | exactly-zero changes: R {zx:.4%}, T_c {zy:.4%}")

# ---------------- quarter table FIRST (decay-first) ----------------
QS12 = sorted(set(PAIRS12[DEC]["q"]) | set(PAIRS12["5m"]["q"]))
qrows = []
for qq in QS12:
    row = {"quarter": qq}
    qn = int(qq[:4]) * 4 + (int(qq[-1]) - 1)
    row["slice"] = "EXP" if qn % 2 == 0 else "CONF"
    for lab in KS:
        d = PAIRS12[lab][PAIRS12[lab]["q"] == qq]
        r2, rs2, bxy, _ = r2_pair(d["x"].values, d["y"].values)
        row[f"n_{lab}"] = len(d)
        row[f"r2_{lab}"] = r2
        row[f"rs2_{lab}"] = rs2
        row[f"b_{lab}"] = bxy
        row[f"pop_{lab}"] = len(d) >= POPMIN[lab]
    qrows.append(row)
QT12 = pd.DataFrame(qrows).set_index("quarter")

print("\nQUARTER TABLE (read BEFORE any pooled number): R^2 of dlog R on dlog T_c; * = not populated")
disp12 = pd.DataFrame(index=QT12.index)
disp12["slice"] = QT12["slice"]
for lab in KS:
    disp12[f"R2_{lab}"] = [("nan" if not np.isfinite(v) else f"{v:.4f}") + ("" if p else "*")
                           for v, p in zip(QT12[f"r2_{lab}"], QT12[f"pop_{lab}"])]
    disp12[f"n_{lab}"] = QT12[f"n_{lab}"]
print(disp12.to_string())

print("\nSame quarters, decision k = 1h only: R^2, rank twin (Spearman^2), OLS slope beta(x~y)")
d1 = pd.DataFrame({
    "slice": QT12["slice"], "n": QT12[f"n_{DEC}"],
    "R2": QT12[f"r2_{DEC}"], "rankR2": QT12[f"rs2_{DEC}"], "beta": QT12[f"b_{DEC}"],
    "populated": QT12[f"pop_{DEC}"]})
print(d1.to_string(float_format=lambda v: f"{v:+.4f}"))

# ---------------- pooled ----------------
POOL12 = {}
for lab in KS:
    popq = QT12.index[QT12[f"pop_{lab}"]]
    d = PAIRS12[lab][PAIRS12[lab]["q"].isin(popq)]
    r2, rs2, bxy, byx = r2_pair(d["x"].values, d["y"].values)
    r_signed = float(stats.pearsonr(d["x"], d["y"]).statistic) if len(d) >= 10 else np.nan
    s_signed = float(stats.spearmanr(d["x"], d["y"]).statistic) if len(d) >= 10 else np.nan
    POOL12[lab] = {"R2": r2, "rankR2": rs2, "beta_xy": bxy, "beta_yx": byx,
                   "pearson": r_signed, "spearman": s_signed, "n": len(d), "n_q": len(popq)}
PT12 = pd.DataFrame(POOL12).T
print("\nPOOLED over populated quarters (full sweep; k = 1h is the ONLY decision k, the rest are census):")
print(PT12[["R2", "rankR2", "pearson", "spearman", "beta_xy", "n", "n_q"]].to_string(
    float_format=lambda v: f"{v:+.4f}"))

P12 = POOL12[DEC]["R2"]
S12 = POOL12[DEC]["rankR2"]
popq1 = QT12.index[QT12[f"pop_{DEC}"]]
q_r2 = QT12.loc[popq1, f"r2_{DEC}"]
f_lo12 = float((q_r2 <= LO_T).mean())
f_hi12 = float((q_r2 >= HI_T).mean())

# ---------------- context, no verdict weight ----------------
print("\nCONTEXT (no verdict weight)")
print(f"  (a) comparability with cell_07 (which used T_s): Spearman(x_1h, y_1h) on T_c = "
      f"{POOL12[DEC]['spearman']:+.4f}   [cell_07 on T_s: -0.222]")
d1h = PAIRS12[DEC][PAIRS12[DEC]["q"].isin(popq1)]
r2_ts, _, _, _ = r2_pair(d1h["x"].values, d1h["ys"].values)
print(f"  (b) the same R^2 computed against T_s instead of T_c: {r2_ts:.4f} "
      f"(vs {P12:.4f} on T_c) — cell_07's leg, re-read as a variance share")
print(f"  (c) reverse reading: for a UNIVARIATE OLS, R^2 is symmetric, so T_c's variation explained by "
      f"R is the SAME {P12:.4f} by construction. Only the slopes differ: "
      f"beta(x~y) {POOL12[DEC]['beta_xy']:+.4f}, beta(y~x) {POOL12[DEC]['beta_yx']:+.4f}")
print(f"  (d) sign of the relation: pooled Pearson {POOL12[DEC]['pearson']:+.4f} -> R and T_c move "
      f"{'OPPOSITELY' if POOL12[DEC]['pearson'] < 0 else 'TOGETHER'} hour to hour")
sgn12 = "".join("+" if v > 0 else "-" for v in QT12.loc[popq1, f"b_{DEC}"].values)
print(f"  (e) slope signs by quarter at 1h: {sgn12}")

# ---------------- the pre-committed rule ----------------
withheld12 = len(popq1) < 3
straddle = ((P12 <= LO_T) != (S12 <= LO_T)) or ((P12 >= HI_T) != (S12 >= HI_T))
if withheld12:
    verdict12 = "INCONCLUSIVE (withheld: < 3 populated quarters at 1h)"
elif P12 >= HI_T or f_hi12 >= F_HI:
    verdict12 = "REFUTED"
elif straddle:
    verdict12 = "INCONCLUSIVE (Pearson and rank readings straddle a threshold)"
elif P12 <= LO_T and S12 <= LO_T and f_lo12 >= F_LO:
    verdict12 = "SUPPORTED"
else:
    verdict12 = "INCONCLUSIVE"

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_12_rule.md):")
print(f"  SUPPORTED if pooled R2_1h <= {LO_T} AND rank twin <= {LO_T} AND R2 <= {LO_T} in >= {F_LO:.0%} of quarters")
print(f"  REFUTED   if pooled R2_1h >= {HI_T} OR R2 >= {HI_T} in >= {F_HI:.0%} of quarters")
print(f"\n  pooled R2_1h      = {P12:.4f}   (threshold {LO_T} / {HI_T})")
print(f"  rank twin (rho^2) = {S12:.4f}")
print(f"  quarters with R2 <= {LO_T}: {f_lo12:.0%}  |  with R2 >= {HI_T}: {f_hi12:.0%}  "
      f"(over {len(popq1)} populated quarters)")
print(f"\n  VERDICT ON D5: {verdict12}")
print(f"  => {(1-P12)*100:.2f}% of R's hour-to-hour variation is NOT the top-trader account leg.")
print("=" * 100)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, axes = plt.subplots(3, 1, figsize=(11.5, 13.0), gridspec_kw={"height_ratios": [1.15, 0.95, 0.95]})

ax = axes[0]
xq = np.arange(len(QS12))
for i, lab in enumerate(KS):
    vals = QT12[f"r2_{lab}"].values
    pop = QT12[f"pop_{lab}"].values
    cols = [PAL[i] if p else "#d9d8d4" for p in pop]
    ax.bar(xq + (i - 1.5) * 0.21, np.nan_to_num(vals), width=0.21, color=cols)
ax.axhline(LO_T, color=GRAY, ls=":", lw=1.0)
ax.axhline(HI_T, color=GRAY, ls="--", lw=1.0)
ax.text(len(QS12) - 0.4, LO_T, f" SUPPORTED <= {LO_T}", fontsize=7, va="bottom", color=GRAY)
ax.text(len(QS12) - 0.4, HI_T, f" REFUTED >= {HI_T}", fontsize=7, va="bottom", color=GRAY)
ax.set_xticks(xq)
ax.set_xticklabels([f"{q}\n{QT12.loc[q, 'slice']}" for q in QS12], fontsize=8)
ax.set_ylabel("R$^2$ of $\\Delta\\log R$ on $\\Delta\\log T_c$")
hnd = [Patch(color=PAL[i], label=f"k = {lab} (pooled R$^2$ {POOL12[lab]['R2']:.4f})") for i, lab in enumerate(KS)]
hnd.append(Patch(color="#d9d8d4", label="grey = quarter not populated at that k (excluded from pooled)"))
ax.set_title(f"D5 {verdict12.split(' (')[0]}: the top-trader account leg explains R$^2$ = {P12:.4f} of R's "
             f"hourly variation — {(1-P12)*100:.1f}% is NOT the top traders", loc="left", fontsize=11)
ax.legend(handles=hnd, frameon=False, fontsize=8, loc="best")

ax = axes[1]
sub = d1h.sample(n=min(6000, len(d1h)), random_state=0)
ax.scatter(sub["y"], sub["x"], s=4, alpha=0.25, color=PAL[0], linewidths=0)
yy = np.linspace(np.percentile(d1h["y"], 0.2), np.percentile(d1h["y"], 99.8), 50)
b0 = float(np.mean(d1h["x"]) - POOL12[DEC]["beta_xy"] * np.mean(d1h["y"]))
ax.plot(yy, b0 + POOL12[DEC]["beta_xy"] * yy, color=PAL[7], lw=1.8,
        label=f"OLS fit: slope {POOL12[DEC]['beta_xy']:+.3f}, R$^2$ {P12:.4f}")
ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
ax.set_xlim(np.percentile(d1h["y"], 0.2), np.percentile(d1h["y"], 99.8))
ax.set_ylim(np.percentile(d1h["x"], 0.2), np.percentile(d1h["x"], 99.8))
ax.set_xlabel("$\\Delta_{1h}\\log T_c$  (top traders, counted in accounts)")
ax.set_ylabel("$\\Delta_{1h}\\log R$  (all accounts)")
ax.set_title(f"The 1h scatter the verdict is read from: a near-round cloud, slope "
             f"{POOL12[DEC]['beta_xy']:+.3f}, n = {len(d1h):,}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
kk = np.arange(len(KS))
w = 0.38
ax.bar(kk - w / 2, [POOL12[l]["R2"] for l in KS], width=w, color=PAL[0], label="R$^2$ (Pearson$^2$) — verdict statistic")
ax.bar(kk + w / 2, [POOL12[l]["rankR2"] for l in KS], width=w, color=PAL[4], label="rank twin (Spearman$^2$) — pre-committed guard")
ax.axhline(LO_T, color=GRAY, ls=":", lw=1.0)
ax.axhline(HI_T, color=GRAY, ls="--", lw=1.0)
ax.set_xticks(kk); ax.set_xticklabels([f"k = {l}" + ("  [DECISION]" if l == DEC else "  [census]") for l in KS], fontsize=8)
ax.set_ylabel("share of R's variation explained")
_mx = float(np.nanmax([max(POOL12[l]["R2"], POOL12[l]["rankR2"]) for l in KS]))
_mxk = max(KS, key=lambda l: max(POOL12[l]["R2"], POOL12[l]["rankR2"]))
ax.set_title(f"Full sweep, every k reported and none selected: the largest reading anywhere is "
             f"{_mx:.4f} (k = {_mxk}), against the {LO_T} SUPPORTED line", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p12 = cellplot(fig, 12, "d5_r_is_not_the_top_traders")
print("\nplot ->", p12)
