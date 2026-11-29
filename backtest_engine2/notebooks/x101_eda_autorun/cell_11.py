# ---------------------------------------------------------------------------------------------
# Cell 11 — EDA H2/D4: when R rises, is there net TAKER BUYING over the SAME window?
# Rule pre-committed in cell_11_rule.md (written before this file existed). Do not edit that file.
#
# TEST : Spearman(x_k, imb_k), x_k = dlog R over k, imb_k = 2*sum(taker_buy_base)/sum(volume) - 1
#        over the SAME trailing window k. Non-overlapping pairs anchored 00:00 UTC, k in {1h,4h,24h};
#        decision on 1h and 24h. Calendar quarters FIRST (decay-first), then pooled.
#        Descriptive slice: all TRAIN where R exists (x101_SPLITS rule 5). NO forward return.
# Flow  : Binance USD-M BTCUSDT PERP 5-min klines. `taker_buy_base` = base volume where the BUYER was
#         the AGGRESSOR (exchange's own label, mapping verified cell_06) -> no tick-rule inference.
#         taker sell = volume - taker_buy_base. Knowable at close_time.
# Price : same file, `close` = TRADE PRINT, used ONLY for the TRAILING return in CONTEXT statistics.
#         The metrics file's o/h/l/c are NOT read (cell_08 look-ahead trap).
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


def naive_utc11(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def fisher_ci(r, n):
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def rank_partial(a, b, c):
    """Spearman of the residuals of rank(a) and rank(b) after each is OLS-regressed on rank(c).
    Exactly as pre-committed in cell_11_rule.md (context only, no verdict weight)."""
    ra, rb, rc = (stats.rankdata(v) for v in (a, b, c))
    X = np.column_stack([np.ones_like(rc), rc])
    res = []
    for y in (ra, rb):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res.append(y - X @ beta)
    return float(stats.spearmanr(res[0], res[1]).statistic)


print("=" * 100)
print("CELL 11 — H2/D4: does a rise in R come with net TAKER BUYING in the same window?")
print("   (descriptive, all TRAIN R-era; no forward return)")
print("=" * 100)

# ---------------- load (TRAIN slice at read) ----------------
m11 = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RCOL])
m11["t"] = naive_utc11(m11["t"])
m11 = m11[(m11["t"] >= TRAIN_LO) & (m11["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m11.index.max() <= TRAIN_HI
on_grid = (m11.index.second == 0) & (m11.index.minute % 5 == 0) & (m11.index.microsecond == 0)
m11 = m11[on_grid]
R11 = m11[RCOL].where(m11[RCOL] > 0).dropna()
print(f"R: {R11.index.min()} -> {R11.index.max()}, {len(R11):,} usable 5-min stamps")

k11 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet"),
                      columns=["t", "t_close", "close", "volume", "taker_buy_base"])
k11["t"] = naive_utc11(k11["t"]); k11["t_close"] = naive_utc11(k11["t_close"])
k11 = k11[(k11["t"] >= TRAIN_LO) & (k11["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo11 = (k11["t_close"] - k11["t"] == pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)).mean()
assert geo11 > 0.9999, geo11
k11["end"] = k11["t"] + pd.Timedelta(minutes=5)
k11 = k11.set_index("end")
assert len(pd.date_range(k11.index.min(), k11.index.max(), freq="5min")) == len(k11), "missing 5m bars"
assert k11.index.max() <= TRAIN_HI + pd.Timedelta(minutes=5)

TBB = k11["taker_buy_base"].astype(float)
VOL = k11["volume"].astype(float)
P11 = k11["close"].astype(float)
# sanity on the flow columns themselves (hygiene, not a verdict input)
bad = int((TBB < 0).sum() + (TBB > VOL * (1 + 1e-9)).sum())
print(f"perp 5m: bar ends {k11.index.min()} -> {k11.index.max()}, {len(k11):,} bars, geometry {geo11:.6f}")
print(f"   taker_buy_base within [0, volume] on all but {bad} bars; "
      f"bar-level taker-buy share mean {float((TBB.sum() / VOL.sum())):.4f} (volume-weighted, whole sample)")
assert bad == 0, bad

# cumulative sums indexed by BAR END -> flow over (t-k, t] = CS(t) - CS(t-k). Exact: no missing bars.
CS_TBB = TBB.cumsum()
CS_VOL = VOL.cumsum()
lR11 = np.log(R11)
lP11 = np.log(P11)

# ---------------- non-overlapping pairs per k ----------------
g0 = R11.index.min().ceil("D")
PAIRS11 = {}
for lab, h in KS.items():
    grid = pd.date_range(g0, TRAIN_HI.floor("h"), freq=f"{h}h")
    lag = grid - pd.Timedelta(hours=h)
    x = lR11.reindex(grid).values - lR11.reindex(lag).values
    tbb = CS_TBB.reindex(grid).values - CS_TBB.reindex(lag).values
    vol = CS_VOL.reindex(grid).values - CS_VOL.reindex(lag).values
    r = (lP11.reindex(grid).values - lP11.reindex(lag).values) * 1e4
    with np.errstate(invalid="ignore", divide="ignore"):
        imb = 2.0 * tbb / vol - 1.0
    ok = np.isfinite(x) & np.isfinite(imb) & np.isfinite(r) & (vol > 0)
    df = pd.DataFrame({"t": grid[ok], "x": x[ok], "imb": imb[ok], "r_bp": r[ok]})
    df["q"] = df["t"].dt.to_period("Q").astype(str)
    qn = df["t"].dt.year * 4 + df["t"].dt.quarter - 1
    df["slice"] = np.where(qn % 2 == 0, "EXP", "CONF")
    assert df["t"].max() <= TRAIN_HI
    assert float(np.nanmax(np.abs(df["imb"]))) <= 1.0 + 1e-9
    PAIRS11[lab] = df
    print(f"k={lab:>3}: {ok.sum():,} of {len(grid):,} grid pairs usable "
          f"(dropped, never bridged: {len(grid) - ok.sum():,})")

# ---------------- quarter table FIRST (decay-first) ----------------
QS11 = sorted(set(PAIRS11["1h"]["q"]))
qrows = []
for qq in QS11:
    row = {"quarter": qq, "slice": PAIRS11["1h"].loc[PAIRS11["1h"]["q"] == qq, "slice"].iloc[0]}
    for lab in KS:
        d = PAIRS11[lab][PAIRS11[lab]["q"] == qq]
        n = len(d)
        row[f"n_{lab}"] = n
        row[f"rho_{lab}"] = float(stats.spearmanr(d["x"], d["imb"]).statistic) if n >= 10 else np.nan
        row[f"pop_{lab}"] = n >= POPMIN[lab]
    qrows.append(row)
QT11 = pd.DataFrame(qrows).set_index("quarter")
print("\nQUARTER TABLE (read first): rho_k = Spearman(dlogR over k, taker imbalance over the same k); "
      "* = not populated")
disp11 = pd.DataFrame(index=QT11.index)
disp11["slice"] = QT11["slice"]
for lab in KS:
    disp11[f"rho_{lab}"] = [f"{v:+.4f}{'' if p else '*'}" for v, p in zip(QT11[f"rho_{lab}"], QT11[f"pop_{lab}"])]
    disp11[f"n_{lab}"] = QT11[f"n_{lab}"]
print(disp11.to_string())

# ---------------- pooled ----------------
POOL11 = {}
for lab in KS:
    popq = QT11.index[QT11[f"pop_{lab}"]]
    d = PAIRS11[lab][PAIRS11[lab]["q"].isin(popq)]
    rho = float(stats.spearmanr(d["x"], d["imb"]).statistic)
    lo, hi = fisher_ci(rho, len(d))
    fpos = float((QT11.loc[popq, f"rho_{lab}"] > 0).mean())
    sub = {}
    for sl in ("EXP", "CONF"):
        ds = d[d["slice"] == sl]
        sub[sl] = float(stats.spearmanr(ds["x"], ds["imb"]).statistic)
    POOL11[lab] = {"rho": rho, "lo": lo, "hi": hi, "n": len(d), "n_q": len(popq), "f_pos": fpos,
                   "rho_EXP": sub["EXP"], "rho_CONF": sub["CONF"],
                   "rho_imb_r": float(stats.spearmanr(d["imb"], d["r_bp"]).statistic),
                   "partial": rank_partial(d["x"].values, d["imb"].values, d["r_bp"].values)}
PT11 = pd.DataFrame(POOL11).T
print("\nPOOLED (populated quarters only; naive Fisher-z 95% CI on non-overlapping pairs):")
print(PT11[["rho", "lo", "hi", "n", "n_q", "f_pos", "rho_EXP", "rho_CONF"]].to_string(
    float_format=lambda v: f"{v:+.4f}"))

# ---------------- context (NO verdict weight) ----------------
print("\nCONTEXT (no verdict weight)")
print("  (a) does the flow column mean anything?  Spearman(imb_k, same-window return r_k):")
for lab in KS:
    print(f"        k={lab:>3}: {POOL11[lab]['rho_imb_r']:+.4f}")
print("  (b) rank-partial Spearman(x_k, imb_k | r_k) — is there aggressive buying BEYOND the price move?")
for lab in KS:
    print(f"        k={lab:>3}: raw {POOL11[lab]['rho']:+.4f}  ->  partial {POOL11[lab]['partial']:+.4f}")

print("  (c) unconditional taker imbalance by window (is the venue's aggressive flow balanced?):")
for lab in KS:
    v = PAIRS11[lab]["imb"]
    print(f"        k={lab:>3}: mean {v.mean():+.4f}  median {v.median():+.4f}  "
          f"IQR [{v.quantile(.25):+.4f}, {v.quantile(.75):+.4f}]  share>0 {float((v > 0).mean()):.3f}")

d24 = PAIRS11["24h"][PAIRS11["24h"]["q"].isin(QT11.index[QT11["pop_24h"]])].copy()
d24["qx"] = pd.qcut(d24["x"], 5, labels=[1, 2, 3, 4, 5])
CQ11 = d24.groupby("qx", observed=True).agg(n=("imb", "size"), x_med=("x", "median"),
                                            imb_mean=("imb", "mean"), imb_med=("imb", "median"),
                                            r_mean_bp=("r_bp", "mean"))
print("\n  (d) same-window 24h taker imbalance by x_24h quintile (pooled edges; the flow twin of cell_10):")
print(CQ11.to_string(float_format=lambda v: f"{v:+.4f}"))
tmb11 = float(CQ11.loc[5, "imb_mean"] - CQ11.loc[1, "imb_mean"])
print(f"        top-minus-bottom quintile imbalance: {tmb11:+.4f}")

# ---------------- decay-first reading at 24h (words, no verdict weight) ----------------
s24 = QT11.loc[QT11["pop_24h"], "rho_24h"]
signs11 = "".join("+" if v > 0 else "-" for v in s24.values)
flips11 = int(sum(signs11[i] != signs11[i + 1] for i in range(len(signs11) - 1)))
trend11 = float(stats.spearmanr(np.arange(len(s24)), s24.values).statistic)
print(f"\nDECAY-FIRST READ at 24h: quarter signs {signs11} ({flips11} sign flips over {len(s24)} quarters); "
      f"Spearman(quarter order, rho) = {trend11:+.3f}")

# ---------------- the pre-committed rule ----------------
def sup_k11(lab):
    p = POOL11[lab]
    return p["rho"] >= RHO_T and p["lo"] > 0 and p["f_pos"] >= F_SUP


def ref_k11(lab):
    p = POOL11[lab]
    return (p["rho"] <= -RHO_T and p["hi"] < 0) or p["f_pos"] <= F_REF


withheld11 = any(POOL11[lab]["n_q"] < 3 for lab in DEC)
if withheld11:
    verdict11 = "INCONCLUSIVE (withheld: < 3 populated quarters)"
elif any(ref_k11(lab) for lab in DEC):
    verdict11 = "REFUTED"
elif all(sup_k11(lab) for lab in DEC):
    verdict11 = "SUPPORTED"
else:
    verdict11 = "INCONCLUSIVE"

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_11_rule.md):")
for lab in DEC:
    p = POOL11[lab]
    print(f"  k={lab:>3}: pooled rho {p['rho']:+.4f} CI [{p['lo']:+.4f}, {p['hi']:+.4f}] n={int(p['n']):,}; "
          f"f_pos {p['f_pos']:.3f} over {int(p['n_q'])} quarters  ->  SUP-level {sup_k11(lab)}, "
          f"REF-trigger {ref_k11(lab)}")
print(f"\n  VERDICT ON D4: {verdict11}")
print("=" * 100)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, axes = plt.subplots(3, 1, figsize=(11.5, 12.5), gridspec_kw={"height_ratios": [1.25, 0.85, 0.8]})

ax = axes[0]
xq = np.arange(len(QS11))
for i, lab in enumerate(KS):
    vals = QT11[f"rho_{lab}"].values
    pop = QT11[f"pop_{lab}"].values
    cols = [PAL[i * 2] if p else "#d9d8d4" for p in pop]
    ax.bar(xq + (i - 1) * 0.26, vals, width=0.26, color=cols)
ax.axhline(0, color=GRAY, lw=0.8)
for thr in (RHO_T, -RHO_T):
    ax.axhline(thr, color=GRAY, ls=":", lw=0.8)
ax.set_xticks(xq)
ax.set_xticklabels([f"{q}\n{QT11.loc[q, 'slice']}" for q in QS11], fontsize=8)
ax.set_ylabel("Spearman(dlogR, same-window taker imbalance)")
hnd = [Patch(color=PAL[i * 2], label=f"k = {lab} (pooled {POOL11[lab]['rho']:+.3f})") for i, lab in enumerate(KS)]
hnd.append(Patch(color="#d9d8d4", label="grey = quarter not populated at that k (excluded from pooled)"))
ax.set_title(f"D4 {verdict11}: 1h pooled rho {POOL11['1h']['rho']:+.3f} "
             f"({POOL11['1h']['f_pos']:.0%} of quarters > 0), 24h pooled rho {POOL11['24h']['rho']:+.3f} "
             f"({POOL11['24h']['f_pos']:.0%} > 0)", loc="left", fontsize=11)
ax.legend(handles=hnd, frameon=False, fontsize=8, loc="best")

ax = axes[1]
ax.bar(CQ11.index.astype(int), CQ11["imb_mean"].values, color=PAL[1], width=0.6, label="mean imbalance")
ax.plot(CQ11.index.astype(int), CQ11["imb_med"].values, "o-", color="black", ms=4, lw=1, label="median")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(["Q1 (R fell most)", "Q2", "Q3", "Q4", "Q5 (R rose most)"])
ax.set_ylabel("taker imbalance over the same 24h")
ax.set_title(f"Flow twin of cell_10: aggressive-flow imbalance over the same day, by quintile of R's 24h "
             f"change; top minus bottom {tmb11:+.4f}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
w = 0.35
kk = np.arange(len(KS))
raw = [POOL11[lab]["rho"] for lab in KS]
par = [POOL11[lab]["partial"] for lab in KS]
ax.bar(kk - w / 2, raw, width=w, color=PAL[0], label="raw Spearman(x, imb)  [the verdict statistic]")
ax.bar(kk + w / 2, par, width=w, color=PAL[3], label="rank-partial given the same-window return  [context]")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(kk); ax.set_xticklabels([f"k = {lab}" for lab in KS])
ax.set_ylabel("Spearman")
ax.set_title("Context: controlling for the same-window price move changes the picture — "
             + ", ".join(f"{lab} {POOL11[lab]['rho']:+.3f} -> {POOL11[lab]['partial']:+.3f}" for lab in KS),
             loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p11 = cellplot(fig, 11, "d4_taker_imbalance_same_window")
print("\nplot ->", p11)
