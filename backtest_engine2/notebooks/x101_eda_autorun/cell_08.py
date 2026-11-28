# ---------------------------------------------------------------------------------------------
# Cell 08 — EDA H2/D2: does R's stamp CLOSE its snapshot window (content of dlogR(t) in (t-5m, t])?
# Rule pre-committed in cell_08_rule.md (written before this file existed). Do not edit that file.
#
# PRIMARY   : 5-min lead-lag Spearman  rho5_k = Sp(dlogR(t), r5(t+k*5m)), k=-6..+6   [EXPLORE]
# SECONDARY : 1-min lead-lag Spearman  rho1_j = Sp(dlogR(t), r1(t+j*1m)), j=-15..+10  [EXPLORE]
# CORROB.   : taker-ratio identity match vs perp kline bar ending at t+m*5m, m=-2..+2 [all TRAIN, no return]
# HYGIENE   : is the metrics file's own `c` = P(t) or P(t+5m)?                       [all TRAIN, no return]
#
# Prices: Binance USD-M BTCUSDT PERP klines, `close` = TRADE PRINT (no quote in TRAIN), knowable at
# close_time. P(u) = close of the bar with close_time u-1ms. TRAIN ONLY, sliced at read.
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
RET, TAK = "count_long_short_ratio", "sum_taker_long_short_vol_ratio"
K5 = list(range(-6, 7))
J1 = list(range(-15, 11))
MOFF = [-2, -1, 0, 1, 2]
PURGE = pd.Timedelta(minutes=30)
MINPEAK, SUPR, REFR = 0.02, 0.20, 0.50


def naive_utc(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def sp(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 100:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(x[ok], y[ok]).statistic), int(ok.sum())


print("=" * 100)
print("CELL 08 — H2/D2: is R knowable at its stamp? (lead-lag of dlogR vs perp returns)")
print("=" * 100)

# ---------------- load (TRAIN slice at read) ----------------
m = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"), columns=["t", RET, TAK, "c"])
m["t"] = naive_utc(m["t"])
m = m[(m["t"] >= TRAIN_LO) & (m["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t").set_index("t")
assert m.index.max() <= TRAIN_HI
on_grid = (m.index.second == 0) & (m.index.minute % 5 == 0) & (m.index.microsecond == 0)
print(f"metrics: {m.index.min()} -> {m.index.max()}, {len(m):,} stamps; on 5-min grid {on_grid.mean():.6f}")
m = m[on_grid]

def load_perp(fname, cols, minutes):
    k = pd.read_parquet(os.path.join(ROOT, "data", fname), columns=cols)
    k["t"] = naive_utc(k["t"]); k["t_close"] = naive_utc(k["t_close"])
    k = k[(k["t"] >= TRAIN_LO) & (k["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
    geo = (k["t_close"] - k["t"] == pd.Timedelta(minutes=minutes) - pd.Timedelta(milliseconds=1)).mean()
    assert geo > 0.9999, f"{fname}: close_time geometry {geo}"
    k["end"] = k["t"] + pd.Timedelta(minutes=minutes)       # instant u at which close = P(u)
    k = k.set_index("end")
    full = pd.date_range(k.index.min(), k.index.max(), freq=f"{minutes}min")
    assert len(full) == len(k), f"{fname}: {len(full) - len(k)} missing bars"
    print(f"{fname}: bars end {k.index.min()} -> {k.index.max()}, {len(k):,} bars, geometry {geo:.6f}, 0 missing")
    return k

p5 = load_perp("binance_btcusdtperp_5m.parquet", ["t", "t_close", "close", "volume", "taker_buy_base"], 5)
p1 = load_perp("binance_btcusdtperp_1m.parquet", ["t", "t_close", "close"], 1)
assert p1.index.max() <= TRAIN_HI + pd.Timedelta(minutes=1) and p5.index.max() <= TRAIN_HI + pd.Timedelta(minutes=5)
lp5 = np.log(p5["close"]); r5 = lp5.diff()                  # r5(u): bar ending at u (regular grid, asserted)
lp1 = np.log(p1["close"]); r1 = lp1.diff()

# ---------------- dlogR on the regular 5-min grid (gaps never bridged) ----------------
Rg = m[RET].where(m[RET] > 0).reindex(pd.date_range(m.index.min(), m.index.max(), freq="5min"))
dR = np.log(Rg) - np.log(Rg.shift(1))

# ---------------- EXPLORE sample with embargo + purge ----------------
t = dR.dropna().index
q = t.to_period("Q")
qn = (t.year * 4 + t.quarter - 1)
is_exp = (qn % 2) == 0
qs = q.start_time
qe = q.end_time
lim = np.minimum(qe.values, np.datetime64(TRAIN_HI))
keep = is_exp & (t >= qs + pd.Timedelta(hours=24)) & ((t + PURGE).values <= lim)
T = t[keep]
TQ = T.to_period("Q").astype(str)
x = dR.reindex(T).values
EXPQ = sorted(set(TQ))
print(f"\nEXPLORE sample after embargo+purge: {len(T):,} stamps in {len(EXPQ)} quarters: "
      + ", ".join(f"{qq} {int((TQ == qq).sum()):,}" for qq in EXPQ))
assert len(EXPQ) == 6, EXPQ

y5 = {k: r5.reindex(T + pd.Timedelta(minutes=5 * k)).values for k in K5}
y1 = {j: r1.reindex(T + pd.Timedelta(minutes=j)).values for j in J1}

# ---------------- decay-first: per-quarter 5-min profile BEFORE pooled ----------------
qrows = {}
for qq in EXPQ:
    mk = (TQ == qq)
    qrows[qq] = {k: sp(x[mk], y5[k][mk])[0] for k in K5}
QT = pd.DataFrame(qrows).T[K5]
print("\nQUARTER TABLE (read first): rho5_k = Spearman(dlogR(t), r5(t + k*5m)); k=0 is the window (t-5m, t]")
print(QT.to_string(float_format=lambda v: f"{v:+.4f}"))

def peak_in_window(rk):
    k0 = max([k for k in K5 if k <= 0], key=lambda k: abs(rk[k]))
    return k0, rk[k0]

def after_ratio(rk, c):
    s = np.sign(c)
    return max(max(s * rk[k], 0.0) for k in K5 if k >= 1) / abs(c)

def implied_lag(rk, c):
    s, thr = np.sign(c), SUPR * abs(c)
    for l in range(0, 7):
        if all(max(s * rk[k], 0.0) <= thr for k in range(l + 1, 7)):
            return l
    return 6

qinfo = []
for qq in EXPQ:
    rk = QT.loc[qq].to_dict()
    k0, cq = peak_in_window(rk)
    kstar = max(K5, key=lambda k: abs(rk[k]))
    leak_like = (kstar >= 1) and (np.sign(rk[kstar]) == np.sign(cq))
    lq = implied_lag(rk, cq) if abs(cq) >= MINPEAK else None
    qinfo.append({"quarter": qq, "k0": k0, "c_q": cq, "k*": kstar, "rho_k*": rk[kstar],
                  "leak_like": leak_like, "A5_q": after_ratio(rk, cq), "ell_q": lq})
QI = pd.DataFrame(qinfo)
print("\nPER-QUARTER alignment: k0 = in-window peak lag, k* = global |rho| peak, leak_like = k*>=1 AND same sign as c_q")
print(QI.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

# ---------------- pooled ----------------
rho5 = {}; n5 = {}
for k in K5:
    rho5[k], n5[k] = sp(x, y5[k])
rho1 = {}; n1 = {}
for j in J1:
    rho1[j], n1[j] = sp(x, y1[j])
k0, c = peak_in_window(rho5)
A5 = after_ratio(rho5, c)
ell_pooled = implied_lag(rho5, c) if abs(c) >= MINPEAK else None
win = [j for j in J1 if -4 <= j <= 0]
s1 = np.sign(sum(rho1[j] for j in win))
A1 = np.mean([max(s1 * rho1[j], 0.0) for j in (1, 2, 3)]) / np.mean([abs(rho1[j]) for j in win])

print("\nPOOLED 5-min profile (full sweep, every k):")
for k in K5:
    tag = "  <- window (t-5m,t]" if k == 0 else ("  (after stamp)" if k > 0 else "")
    print(f"   k={k:+d}  n={n5[k]:,}  rho5 {rho5[k]:+.4f}{tag}")
print("\nPOOLED 1-min profile (full sweep, every j; window minutes j=-4..0):")
print("   " + "  ".join(f"{j:+d}:{rho1[j]:+.4f}" for j in J1))
print(f"\n   in-window peak k0={k0:+d}, c={c:+.4f}   A5 = {A5:.4f}   A1 = {A1:.4f}   pooled ell = {ell_pooled}")

# ---------------- PIT mechanism for ell (rule item 2-4) ----------------
pit = []
seen = []
for i, row in QI.iterrows():
    L = max(seen) if seen else 1
    viol = (row["ell_q"] is not None) and (row["ell_q"] > L)
    pit.append({"quarter": row["quarter"], "L_q (PIT, used)": L, "ell_q (own)": row["ell_q"], "leak let through": viol})
    if row["ell_q"] is not None:
        seen.append(int(row["ell_q"]))
PIT = pd.DataFrame(pit)
n_viol = int(PIT["leak let through"].sum())
print("\nPIT lag series (L_q = worst ell over EARLIER EXPLORE quarters; default 1 for the first):")
print(PIT.to_string(index=False))
print(f"   RESULT OF FOLLOWING THE PIT RULE: {n_viol} of {len(PIT)} quarters had a leak the PIT lag let through")
ells = [e for e in [ell_pooled] + list(QI["ell_q"]) if e is not None]
ell_final = max(ells) if ells else None

# ---------------- CORROBORATION: taker-ratio identity match (all TRAIN, descriptive) ----------------
kr = p5["taker_buy_base"] / (p5["volume"] - p5["taker_buy_base"])
tk = m[TAK].where(m[TAK] > 0)
tk = tk[tk.notna()]
tq_all = tk.index.to_period("Q").astype(str)
tm_rows = []
for mo in MOFF:
    kv = kr.reindex(tk.index + pd.Timedelta(minutes=5 * mo)).values
    rel = np.abs(tk.values / kv - 1)
    ok = np.isfinite(rel)
    for tol in (1e-6, 1e-3):
        hit = ok & (rel <= tol)
        tm_rows.append({"m": mo, "tol": tol, "quarter": "ALL", "share": hit.sum() / ok.sum(), "n": int(ok.sum())})
        for qq in sorted(set(tq_all)):
            mk = (tq_all == qq) & ok
            if mk.sum() > 0:
                tm_rows.append({"m": mo, "tol": tol, "quarter": qq, "share": (hit & (tq_all == qq)).sum() / mk.sum(),
                                "n": int(mk.sum())})
TM = pd.DataFrame(tm_rows)
print("\nTAKER-RATIO IDENTITY MATCH (share of stamps where archive ratio == kline tbb/(vol-tbb) of bar ending t+m*5m):")
print(TM[TM.quarter == "ALL"].pivot(index="m", columns="tol", values="share").to_string(float_format=lambda v: f"{v:.6f}"))
TMq = TM[(TM.tol == 1e-6) & (TM.quarter != "ALL")].pivot(index="quarter", columns="m", values="share")
print("   by quarter, tol 1e-6:")
print(TMq.to_string(float_format=lambda v: f"{v:.4f}"))
best_m = int(TM[(TM.quarter == "ALL") & (TM.tol == 1e-6)].set_index("m")["share"].idxmax())

# ---------------- HYGIENE: the metrics file's own `c` ----------------
cc = m["c"].dropna()
at_t = p5["close"].reindex(cc.index).values
at_t5 = p5["close"].reindex(cc.index + pd.Timedelta(minutes=5)).values
h_t = np.nanmean(np.abs(cc.values - at_t) <= 1e-8 * np.abs(cc.values))
h_t5 = np.nanmean(np.abs(cc.values - at_t5) <= 1e-8 * np.abs(cc.values))
print(f"\nHYGIENE: metrics `c` == P(t) on {h_t:.6f} of {len(cc):,} rows;  == P(t+5m) on {h_t5:.6f}")

# ---------------- the pre-committed rule ----------------
n_leak = int(QI["leak_like"].sum())
crit_a = abs(c) >= MINPEAK
crit_b = A5 <= SUPR
crit_c = (len(QI) - n_leak) >= 5
crit_d = A1 <= SUPR
ref = crit_a and (A5 >= REFR or A1 >= REFR or n_leak >= 2)
verdict = "SUPPORTED" if (crit_a and crit_b and crit_c and crit_d) else ("REFUTED" if ref else "INCONCLUSIVE")
if verdict == "SUPPORTED":
    lag_exec = (ell_final if ell_final is not None else 0) + 1
elif verdict == "REFUTED":
    lag_exec = ell_final + 1
else:
    lag_exec = 2

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_08_rule.md):")
print(f"  (a) pooled |c| = {abs(c):.4f} (k0={k0:+d})     >= {MINPEAK}: {crit_a}")
print(f"  (b) pooled A5  = {A5:.4f}                SUP <= {SUPR}: {crit_b}   REF >= {REFR}: {A5 >= REFR}")
print(f"  (c) leak-like quarters = {n_leak} of {len(QI)}   SUP <= 1: {crit_c}   REF >= 2: {n_leak >= 2}")
print(f"  (d) A1         = {A1:.4f}                SUP <= {SUPR}: {crit_d}   REF >= {REFR}: {A1 >= REFR}")
print(f"  ell: pooled {ell_pooled}, per quarter {list(QI['ell_q'])}, ell_final (worst case) = {ell_final}")
print(f"  taker match best offset m = {best_m:+d} (corroboration, no verdict weight)")
print(f"\n  VERDICT ON D2: {verdict}   -> execution lag handed to D12/D13/D17 = {lag_exec} five-minute bar(s)")
print("=" * 100)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11.5, 11), gridspec_kw={"height_ratios": [1.1, 1.0, 0.9]})

ax = axes[0]
ax.axvspan(-0.5, 0.5, color=GRID if False else "#e5e4e0", alpha=0.6, lw=0)
ax.bar(K5, [rho5[k] for k in K5], color=[PAL[0] if k <= 0 else PAL[5] for k in K5], width=0.6,
       label="pooled EXPLORE")
for i, qq in enumerate(EXPQ):
    ax.plot(K5, QT.loc[qq].values, marker="o", ms=3, lw=0.8, color=PAL[(i + 1) % len(PAL)], alpha=0.8, label=qq)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(K5); ax.set_xlabel("k: offset of the 5-min perp return bar from the R stamp (bars; 0 = window ending at t)")
ax.set_ylabel("Spearman(dlogR, r5)")
ax.set_title(f"D2 {verdict}: R's 5-min change co-moves with the bar ending AT its stamp (c={c:+.3f}); "
             f"same-signed content after the stamp A5={A5:.2f}", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=7, ncol=4, loc="best")

ax = axes[1]
ax.axvspan(-4.5, 0.5, color="#e5e4e0", alpha=0.6, lw=0)
ax.bar(J1, [rho1[j] for j in J1], color=[PAL[0] if j <= 0 else PAL[5] for j in J1], width=0.7)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(J1); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("j: offset of the 1-min perp return from the R stamp (minutes; shaded = window minutes -4..0)")
ax.set_ylabel("Spearman(dlogR, r1)")
ax.set_title(f"1-min profile: after-stamp leak ratio A1={A1:.2f} (SUP <= {SUPR}, REF >= {REFR})", loc="left", fontsize=11)

ax = axes[2]
allm = TM[(TM.quarter == "ALL")]
for i, tol in enumerate((1e-6, 1e-3)):
    s = allm[allm.tol == tol].set_index("m")["share"]
    ax.bar(np.array(MOFF) + (i - 0.5) * 0.35, s.values, width=0.35, color=PAL[i * 2], label=f"tol {tol:g}")
ax.set_xticks(MOFF); ax.set_xlabel("m: kline bar ending at t + m*5m")
ax.set_ylabel("share of stamps matching")
ax.set_ylim(0, 1.05)
ax.set_title(f"Corroboration: archive taker ratio matches the kline bar ending at t{best_m:+d}*5m; "
             f"hygiene: metrics `c` = P(t+5m) on {h_t5:.1%} of rows", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p = cellplot(fig, 8, "d2_stamp_alignment")
print("\nplot ->", p)
