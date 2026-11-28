# ---------------------------------------------------------------------------------------------
# Cell 10 — EDA H2/D6: when R rises, does price rise over the SAME window (a concession)?
# Rule pre-committed in cell_10_rule.md (written before this file existed). Do not edit that file.
#
# TEST : Spearman(x_k, r_k), x_k = dlog R over k, r_k = dlog P over the same k (TRAILING, not forward),
#        non-overlapping pairs anchored 00:00 UTC, k in {1h, 4h, 24h}; decision on 1h and 24h.
#        Calendar quarters first (decay-first), then pooled. Descriptive slice: all TRAIN where R exists.
# Price: Binance USD-M BTCUSDT PERP 5-min klines, `close` = TRADE PRINT, knowable at close_time.
#        P(u) = close of the bar ending at u. The metrics file's o/h/l/c are NOT read (cell_08 trap).
# No forward return is computed anywhere in this cell.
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
KS = {"1h": 1, "4h": 4, "24h": 24}
DEC = ("1h", "24h")
POPMIN = {"1h": 300, "4h": 75, "24h": 30}
RHO_T, F_SUP, F_REF = 0.05, 0.75, 0.25
C08_5M = 0.301                                  # cell_08 pooled in-window rho (EXPLORE), already logged


def naive_utc10(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


print("=" * 100)
print("CELL 10 — H2/D6: same-window co-movement of dlogR and the perp return (descriptive, all TRAIN R-era)")
print("=" * 100)

# ---------------- load (TRAIN slice at read) ----------------
m10 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RCOL])
m10["t"] = naive_utc10(m10["t"])
m10 = m10[(m10["t"] >= TRAIN_LO) & (m10["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m10.index.max() <= TRAIN_HI
on_grid = (m10.index.second == 0) & (m10.index.minute % 5 == 0) & (m10.index.microsecond == 0)
m10 = m10[on_grid]
R10 = m10[RCOL].where(m10[RCOL] > 0).dropna()
print(f"R: {R10.index.min()} -> {R10.index.max()}, {len(R10):,} usable 5-min stamps")

k10 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet"), columns=["t", "t_close", "close"])
k10["t"] = naive_utc10(k10["t"]); k10["t_close"] = naive_utc10(k10["t_close"])
k10 = k10[(k10["t"] >= TRAIN_LO) & (k10["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo10 = (k10["t_close"] - k10["t"] == pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).mean()
assert geo10 > 0.9999, geo10
k10["end"] = k10["t"] + pd.Timedelta(minutes=5)
P10 = k10.set_index("end")["close"].astype(float)
assert len(pd.date_range(P10.index.min(), P10.index.max(), freq="5min")) == len(P10), "missing 5m bars"
assert P10.index.max() <= TRAIN_HI + pd.Timedelta(minutes=5)
print(f"perp 5m trade prints: bar ends {P10.index.min()} -> {P10.index.max()}, {len(P10):,} bars, geometry {geo10:.6f}")

lR = np.log(R10)
lP = np.log(P10)

# ---------------- non-overlapping pairs per k ----------------
g0 = R10.index.min().ceil("D")
PAIRS = {}
for lab, h in KS.items():
    grid = pd.date_range(g0, TRAIN_HI.floor("h"), freq=f"{h}h")
    lag = grid - pd.Timedelta(hours=h)
    x = lR.reindex(grid).values - lR.reindex(lag).values
    r = (lP.reindex(grid).values - lP.reindex(lag).values) * 1e4
    ok = np.isfinite(x) & np.isfinite(r)
    df = pd.DataFrame({"t": grid[ok], "x": x[ok], "r_bp": r[ok]})
    df["q"] = df["t"].dt.to_period("Q").astype(str)
    qn = df["t"].dt.year * 4 + df["t"].dt.quarter - 1
    df["slice"] = np.where(qn % 2 == 0, "EXP", "CONF")
    assert df["t"].max() <= TRAIN_HI
    PAIRS[lab] = df
    print(f"k={lab:>3}: {ok.sum():,} of {len(grid):,} grid pairs usable (dropped, never bridged: {len(grid) - ok.sum():,})")

# ---------------- quarter table FIRST (decay-first) ----------------
QS = sorted(set(PAIRS["1h"]["q"]))
qrows = []
for qq in QS:
    row = {"quarter": qq, "slice": PAIRS["1h"].loc[PAIRS["1h"]["q"] == qq, "slice"].iloc[0]}
    for lab in KS:
        d = PAIRS[lab][PAIRS[lab]["q"] == qq]
        n = len(d)
        row[f"n_{lab}"] = n
        row[f"rho_{lab}"] = float(stats.spearmanr(d["x"], d["r_bp"]).statistic) if n >= 10 else np.nan
        row[f"pop_{lab}"] = n >= POPMIN[lab]
    qrows.append(row)
QT10 = pd.DataFrame(qrows).set_index("quarter")
print("\nQUARTER TABLE (read first): rho_k = Spearman(dlogR over k, same-window perp return over k); * = not populated")
disp = pd.DataFrame(index=QT10.index)
disp["slice"] = QT10["slice"]
for lab in KS:
    disp[f"rho_{lab}"] = [f"{v:+.4f}{'' if p else '*'}" for v, p in zip(QT10[f"rho_{lab}"], QT10[f"pop_{lab}"])]
    disp[f"n_{lab}"] = QT10[f"n_{lab}"]
print(disp.to_string())

# ---------------- pooled ----------------
POOL = {}
for lab in KS:
    popq = QT10.index[QT10[f"pop_{lab}"]]
    d = PAIRS[lab][PAIRS[lab]["q"].isin(popq)]
    rho = float(stats.spearmanr(d["x"], d["r_bp"]).statistic)
    lo, hi = fisher_ci(rho, len(d))
    fpos = float((QT10.loc[popq, f"rho_{lab}"] > 0).mean())
    sub = {}
    for sl in ("EXP", "CONF"):
        ds = d[d["slice"] == sl]
        sub[sl] = float(stats.spearmanr(ds["x"], ds["r_bp"]).statistic)
    POOL[lab] = {"rho": rho, "lo": lo, "hi": hi, "n": len(d), "n_q": len(popq),
                 "f_pos": fpos, "rho_EXP": sub["EXP"], "rho_CONF": sub["CONF"]}
PT10 = pd.DataFrame(POOL).T
print("\nPOOLED (populated quarters only; naive Fisher-z 95% CI on non-overlapping pairs):")
print(PT10.to_string(float_format=lambda v: f"{v:+.4f}"))
print(f"   time-scale profile (context): 5m {C08_5M:+.3f} (cell_08, EXPLORE) -> "
      + " -> ".join(f"{lab} {POOL[lab]['rho']:+.3f}" for lab in KS))

# ---------------- decay-first reading at 24h (words, no verdict weight) ----------------
s24 = QT10.loc[QT10["pop_24h"], "rho_24h"]
signs = "".join("+" if v > 0 else "-" for v in s24.values)
flips = int(sum(signs[i] != signs[i + 1] for i in range(len(signs) - 1)))
sp_trend = float(stats.spearmanr(np.arange(len(s24)), s24.values).statistic)
print(f"\nDECAY-FIRST READ at 24h: quarter signs {signs} ({flips} sign flips over {len(s24)} quarters); "
      f"Spearman(quarter order, rho) = {sp_trend:+.3f}")

# ---------------- context: concession size by x_24h quintile ----------------
d24 = PAIRS["24h"][PAIRS["24h"]["q"].isin(QT10.index[QT10["pop_24h"]])].copy()
d24["qx"] = pd.qcut(d24["x"], 5, labels=[1, 2, 3, 4, 5])
CQ = d24.groupby("qx", observed=True).agg(n=("r_bp", "size"), x_med=("x", "median"),
                                          r_mean_bp=("r_bp", "mean"), r_med_bp=("r_bp", "median"))
print("\nCONTEXT: same-window 24h return by x_24h quintile (pooled edges; descriptive)")
print(CQ.to_string(float_format=lambda v: f"{v:+.4f}"))
tmb = float(CQ.loc[5, "r_mean_bp"] - CQ.loc[1, "r_mean_bp"])
tmb_med = float(CQ.loc[5, "r_med_bp"] - CQ.loc[1, "r_med_bp"])
print(f"   top-minus-bottom quintile: mean {tmb:+.1f} bp, median {tmb_med:+.1f} bp")

# ---------------- the pre-committed rule ----------------
def sup_k(lab):
    p = POOL[lab]
    return p["rho"] >= RHO_T and p["lo"] > 0 and p["f_pos"] >= F_SUP

def ref_k(lab):
    p = POOL[lab]
    return (p["rho"] <= -RHO_T and p["hi"] < 0) or p["f_pos"] <= F_REF

withheld = any(POOL[lab]["n_q"] < 3 for lab in DEC)
if withheld:
    verdict10 = "INCONCLUSIVE (withheld: < 3 populated quarters)"
elif any(ref_k(lab) for lab in DEC):
    verdict10 = "REFUTED"
elif all(sup_k(lab) for lab in DEC):
    verdict10 = "SUPPORTED"
else:
    verdict10 = "INCONCLUSIVE"

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_10_rule.md):")
for lab in DEC:
    p = POOL[lab]
    print(f"  k={lab:>3}: pooled rho {p['rho']:+.4f} CI [{p['lo']:+.4f}, {p['hi']:+.4f}] n={int(p['n']):,}; "
          f"f_pos {p['f_pos']:.3f} over {int(p['n_q'])} quarters  ->  SUP-level {sup_k(lab)}, REF-trigger {ref_k(lab)}")
print(f"\n  VERDICT ON D6: {verdict10}")
print("=" * 100)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, figsize=(11.5, 9.5), gridspec_kw={"height_ratios": [1.2, 0.9]})

ax = axes[0]
xq = np.arange(len(QS))
for i, lab in enumerate(KS):
    vals = QT10[f"rho_{lab}"].values
    pop = QT10[f"pop_{lab}"].values
    cols = [PAL[i * 2] if p else "#d9d8d4" for p in pop]
    ax.bar(xq + (i - 1) * 0.26, vals, width=0.26, color=cols, label=f"k = {lab} (pooled {POOL[lab]['rho']:+.3f})")
ax.axhline(0, color=GRAY, lw=0.8)
for thr in (RHO_T, -RHO_T):
    ax.axhline(thr, color=GRAY, ls=":", lw=0.8)
ax.set_xticks(xq)
ax.set_xticklabels([f"{q}\n{QT10.loc[q, 'slice']}" for q in QS], fontsize=8)
ax.set_ylabel("Spearman(dlogR, same-window return)")
from matplotlib.patches import Patch
hnd = [Patch(color=PAL[i * 2], label=f"k = {lab} (pooled {POOL[lab]['rho']:+.3f})") for i, lab in enumerate(KS)]
hnd.append(Patch(color="#d9d8d4", label="grey = quarter not populated at that k (excluded from pooled)"))
ax.set_title(f"D6 {verdict10}: 1h pooled rho {POOL['1h']['rho']:+.3f} ({POOL['1h']['f_pos']:.0%} of quarters > 0), "
             f"24h pooled rho {POOL['24h']['rho']:+.3f} ({POOL['24h']['f_pos']:.0%} > 0)", loc="left", fontsize=11)
ax.legend(handles=hnd, frameon=False, fontsize=8, loc="lower left")

ax = axes[1]
ax.bar(CQ.index.astype(int), CQ["r_mean_bp"].values, color=PAL[1], width=0.6, label="mean")
ax.plot(CQ.index.astype(int), CQ["r_med_bp"].values, "o-", color="black", ms=4, lw=1, label="median")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels(["Q1 (R fell most)", "Q2", "Q3", "Q4", "Q5 (R rose most)"])
ax.set_ylabel("same-window 24h perp return (bp)")
ax.set_title(f"Context: 24h return over the same day, by quintile of R's 24h change; top minus bottom "
             f"{tmb:+.0f} bp (mean), {tmb_med:+.0f} bp (median)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p10 = cellplot(fig, 10, "d6_same_window_concession")
print("\nplot ->", p10)
