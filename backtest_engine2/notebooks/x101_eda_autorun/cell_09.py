# ---------------------------------------------------------------------------------------------
# Cell 09 — EDA H2/D3: are perp TRADE-PRINT closes a usable proxy for MID returns at 1-24h?
# Rule pre-committed in cell_09_rule.md (written before this file existed). Do not edit that file.
#
# PRIMARY : Roll (1984) effective half-spread via the ENGINE primitive
#           data_hygiene.roll_effective_spread (data-hygiene standing rule 5), per EXPLORE quarter,
#           at samplings {1m, 5m, 1h}; bounce share S = 2c^2 / Var(h-hour return), decision at h=4h.
# CONTEXT : Spearman ACF of 5-min returns at lags 1..3; mechanical part of cell_08's k=+1 dip;
#           2022Q1 split at the 0.01 -> 0.1 tick change. No verdict weight.
#
# Price: Binance USD-M BTCUSDT PERP 1-min klines, `close` = TRADE PRINT (no quote in TRAIN), knowable
# at close_time. P(u) = close of the bar ending at u. TRAIN ONLY, sliced at read. EXPLORE windows only.
# No predictor is read: unconditional autocovariances and variances only.
# ---------------------------------------------------------------------------------------------
import os, sys, importlib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import data_hygiene as dh
importlib.reload(dh)

TRAIN_LO = pd.Timestamp("2017-08-18")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")
R_START = pd.Timestamp("2020-09-01")
EXPQ9 = ["2020Q3", "2021Q1", "2021Q3", "2022Q1", "2022Q3", "2023Q1"]
SAMP = {"1m": 1, "5m": 5, "1h": 60}
HZ = [1, 2, 4, 8, 12, 24]
DEC_H, THR = 4, 0.01
TICK_CHANGE = pd.Timestamp("2022-02-16")
C08_INWIN, C08_K1 = 0.301, -0.034          # cell_08 pooled rho5 at k=0 and k=+1 (already logged)


def naive_utc9(s):
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


print("=" * 100)
print("CELL 09 — H2/D3: can perp trade prints stand in for the mid? (Roll bounce, EXPLORE quarters)")
print("=" * 100)

# ---------------- load (TRAIN slice at read) ----------------
k9 = pd.read_parquet(os.path.join(ROOT, "data", "binance_btcusdtperp_1m.parquet"), columns=["t", "t_close", "close"])
k9["t"] = naive_utc9(k9["t"]); k9["t_close"] = naive_utc9(k9["t_close"])
k9 = k9[(k9["t"] >= TRAIN_LO) & (k9["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")
geo9 = (k9["t_close"] - k9["t"] == pd.Timedelta(minutes=1) - pd.Timedelta(milliseconds=1)).mean()
assert geo9 > 0.9999, geo9
k9["end"] = k9["t"] + pd.Timedelta(minutes=1)
P9 = k9.set_index("end")["close"].astype(float)
assert len(pd.date_range(P9.index.min(), P9.index.max(), freq="1min")) == len(P9), "missing 1m bars"
assert P9.index.max() <= TRAIN_HI + pd.Timedelta(minutes=1)
print(f"perp 1m trade prints: bar ends {P9.index.min()} -> {P9.index.max()}, {len(P9):,} bars, "
      f"close_time geometry {geo9:.6f}, 0 missing")

# ---------------- EXPLORE windows ----------------
WIN = {}
for qq in EXPQ9:
    per = pd.Period(qq, freq="Q")
    ws = max(per.start_time + pd.Timedelta(hours=24), R_START)
    we = min(per.end_time, TRAIN_HI)
    WIN[qq] = (ws, we)
    assert we <= TRAIN_HI
print("EXPLORE windows W_q: " + "; ".join(f"{q} {a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M}" for q, (a, b) in WIN.items()))


def win_prices(ws, we):
    return P9[(P9.index >= ws) & (P9.index <= we)]


def sample(Pq, mins):
    return Pq if mins == 1 else Pq[(Pq.index.minute % mins) == 0]


# ---------------- per quarter FIRST (decay-first) ----------------
rows_c, rows_v, rows_acf = [], [], []
for qq in EXPQ9:
    ws, we = WIN[qq]
    Pq = win_prices(ws, we)
    for s, mins in SAMP.items():
        Ps = sample(Pq, mins)
        c = dh.roll_effective_spread(Ps)                      # ENGINE PRIMITIVE, bp of price; NaN if cov>=0
        ac_dp = Ps.diff().dropna().autocorr(1)                # shown only to explain a NaN
        rows_c.append({"quarter": qq, "s": s, "c_bp": c, "n": len(Ps) - 1, "ac1_dp": ac_dp})
    for h in HZ:
        grid = pd.date_range(ws, we, freq=f"{h}h")
        lp = np.log(P9.reindex(grid))
        assert lp.notna().all()
        r = np.diff(lp.values) * 1e4                          # non-overlapping h-hour log returns, bp
        rows_v.append({"quarter": qq, "h": h, "V_bp2": float(np.var(r, ddof=1)), "m": len(r)})
    r5 = np.diff(np.log(sample(Pq, 5).values))
    for L in (1, 2, 3):
        rows_acf.append({"quarter": qq, "lag": L, "rho": float(stats.spearmanr(r5[:-L], r5[L:]).statistic),
                         "n": len(r5) - L})

C9 = pd.DataFrame(rows_c)
V9 = pd.DataFrame(rows_v)
A9 = pd.DataFrame(rows_acf)
Ct = C9.pivot(index="quarter", columns="s", values="c_bp").loc[EXPQ9, list(SAMP)]
Nt = C9.pivot(index="quarter", columns="s", values="n").loc[EXPQ9, list(SAMP)]
Vt = V9.pivot(index="quarter", columns="h", values="V_bp2").loc[EXPQ9, HZ]
Mt = V9.pivot(index="quarter", columns="h", values="m").loc[EXPQ9, HZ]
C0 = Ct.fillna(0.0)                                           # NaN = no detectable bounce -> 0 (rule)
cwc = C0.max(axis=1)
cmin = C0.min(axis=1)
Swc = (2 * cwc.values[:, None] ** 2) / Vt
Smin = (2 * cmin.values[:, None] ** 2) / Vt

print("\nQUARTER TABLE 1 (read first): Roll effective half-spread c_{q,s} in bp (NaN = serial cov >= 0)")
print(Ct.to_string(float_format=lambda v: f"{v:.4f}"))
print("   lag-1 autocorrelation of price changes, same samplings (why a NaN is a NaN):")
print(C9.pivot(index="quarter", columns="s", values="ac1_dp").loc[EXPQ9, list(SAMP)].to_string(float_format=lambda v: f"{v:+.4f}"))
print(f"   worst case c^wc_q: " + ", ".join(f"{q} {v:.3f}" for q, v in cwc.items()))
print(f"   most favourable c^min_q: " + ", ".join(f"{q} {v:.3f}" for q, v in cmin.items()))
print("\nQUARTER TABLE 2: variance of non-overlapping h-hour log returns V_{q,h} (bp^2); sd in brackets")
print(pd.DataFrame({h: [f"{Vt.loc[q, h]:,.0f} ({np.sqrt(Vt.loc[q, h]):.0f})" for q in EXPQ9] for h in HZ},
                   index=EXPQ9).to_string())
print("\nQUARTER TABLE 3: bounce share S^wc_{q,h} = 2 c^wc^2 / V  (full sweep; decision column h=4)")
print(Swc.to_string(float_format=lambda v: f"{v:.4%}"))
print("   most favourable S^min_{q,h}:")
print(Smin.to_string(float_format=lambda v: f"{v:.4%}"))

# ---------------- pooled = aggregation of per-quarter outputs (never a concatenated series) ----------------
c_pool = {s: float(np.sqrt((Nt[s] * C0[s] ** 2).sum() / Nt[s].sum())) for s in SAMP}
V_pool = {h: float((Mt[h] * Vt[h]).sum() / Mt[h].sum()) for h in HZ}
cwc_p, cmin_p = max(c_pool.values()), min(c_pool.values())
Swc_p = {h: 2 * cwc_p ** 2 / V_pool[h] for h in HZ}
Smin_p = {h: 2 * cmin_p ** 2 / V_pool[h] for h in HZ}
all_nan_pool = all(Ct[s].isna().all() for s in SAMP)
print("\nPOOLED (n-weighted c^2 over quarters; m-weighted V):")
print("   c_pool,s: " + ", ".join(f"{s} {v:.4f} bp" for s, v in c_pool.items()))
print("   h     V_pool(bp^2)   sd(bp)   S^wc      S^min")
for h in HZ:
    tag = "   <- decision horizon" if h == DEC_H else ""
    print(f"   {h:>2}h  {V_pool[h]:>12,.0f}  {np.sqrt(V_pool[h]):>7.1f}  {Swc_p[h]:.4%}  {Smin_p[h]:.4%}{tag}")

# ---------------- PIT allowance (rule items 2-4) ----------------
pit = []
for i, qq in enumerate(EXPQ9):
    if i == 0:
        pit.append({"quarter": qq, "A_q (PIT)": np.nan, "own c^wc": cwc[qq], "share with A_q @4h": np.nan,
                    "A_q too small": None})
        continue
    A = float(cwc.iloc[:i].max())
    sh = 2 * A ** 2 / Vt.loc[qq, DEC_H]
    pit.append({"quarter": qq, "A_q (PIT)": A, "own c^wc": cwc[qq], "share with A_q @4h": sh,
                "A_q too small": bool(cwc[qq] > A)})
PIT9 = pd.DataFrame(pit)
n_pit_over = int((PIT9["share with A_q @4h"] > THR).sum())
n_pit_small = int((PIT9["A_q too small"] == True).sum())
print("\nPIT allowance series (A_q = worst c^wc over EARLIER EXPLORE quarters; 2020Q3 not scored):")
print(PIT9.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"   RESULT OF FOLLOWING THE PIT RULE: share > 1% at 4h in {n_pit_over} of 5 scored quarters; "
      f"allowance too small in {n_pit_small} of 5")

# ---------------- context (no verdict weight) ----------------
At = A9.pivot(index="quarter", columns="lag", values="rho").loc[EXPQ9]
An = A9.pivot(index="quarter", columns="lag", values="n").loc[EXPQ9]
acf_pool = {L: float((At[L] * An[L]).sum() / An[L].sum()) for L in (1, 2, 3)}
print("\nCONTEXT: Spearman ACF of 5-min perp returns (Roll bounce acts at lag 1 only)")
print(At.to_string(float_format=lambda v: f"{v:+.4f}"))
print("   pooled (n-weighted): " + ", ".join(f"lag {L} {v:+.4f}" for L, v in acf_pool.items()))
mech = C08_INWIN * acf_pool[1]
print(f"CONTEXT: mechanical part of cell_08's k=+1 dip ~ {C08_INWIN:+.3f} x ac1 {acf_pool[1]:+.4f} = {mech:+.4f} "
      f"vs observed {C08_K1:+.3f} -> {mech / C08_K1:.0%} of it (product-of-correlations approximation)")
ws, we = WIN["2022Q1"]
Pq = win_prices(ws, we)
split = {}
for lab, part in (("pre 2022-02-16 (tick 0.01)", Pq[Pq.index < TICK_CHANGE]),
                  ("from 2022-02-16 (tick 0.1)", Pq[Pq.index >= TICK_CHANGE])):
    split[lab] = {s: dh.roll_effective_spread(sample(part, SAMP[s])) for s in ("1m", "5m")}
    print(f"CONTEXT: 2022Q1 {lab}: c_1m {split[lab]['1m']:.4f} bp, c_5m {split[lab]['5m']:.4f} bp  (n 1m = {len(part)-1:,})")

# ---------------- the pre-committed rule ----------------
q_wc_ok = int((Swc[DEC_H] <= THR).sum())
q_min_over = int((Smin[DEC_H] > THR).sum())
crit_a = Swc_p[DEC_H] <= THR
crit_b = q_wc_ok >= 5
crit_c = Smin_p[DEC_H] > THR
crit_d = q_min_over >= 2
if all_nan_pool:
    verdict9 = "INCONCLUSIVE"
elif crit_a and crit_b:
    verdict9 = "SUPPORTED"
elif crit_c or crit_d:
    verdict9 = "REFUTED"
else:
    verdict9 = "INCONCLUSIVE"

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_09_rule.md), decision horizon h = 4h, threshold 1%:")
print(f"  (a) pooled S^wc_4h  = {Swc_p[DEC_H]:.4%}   SUP <= 1%: {crit_a}")
print(f"  (b) quarters with S^wc_4h <= 1% = {q_wc_ok} of 6   SUP >= 5: {crit_b}")
print(f"  (c) pooled S^min_4h = {Smin_p[DEC_H]:.4%}   REF > 1%: {crit_c}")
print(f"  (d) quarters with S^min_4h > 1% = {q_min_over} of 6   REF >= 2: {crit_d}")
print(f"  c at every sampling NaN in every quarter: {all_nan_pool}")
print(f"\n  VERDICT ON D3: {verdict9}")
print("=" * 100)

# ---------------- plot ----------------
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11.5, 11.5), gridspec_kw={"height_ratios": [1.0, 1.1, 0.8]})

ax = axes[0]
xl = EXPQ9 + ["pooled"]
x = np.arange(len(xl))
for i, s in enumerate(SAMP):
    vals = list(C0[s].values) + [c_pool[s]]
    raw = list(Ct[s].values) + [c_pool[s] if not all_nan_pool else np.nan]
    ax.bar(x + (i - 1) * 0.26, vals, width=0.26, color=PAL[i * 2], label=f"sampled every {s}")
    for xi, v, rv in zip(x + (i - 1) * 0.26, vals, raw):
        ax.text(xi, v, "n/a" if (isinstance(rv, float) and np.isnan(rv)) else f"{v:.2f}",
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(xl)
ax.set_ylabel("Roll half-spread c (bp)")
ax.set_title(f"D3 {verdict9}: the bounce in perp trade prints is at most {cwc_p:.2f} bp (worst sampling, pooled) — "
             f"{Swc_p[DEC_H]:.2%} of a 4h return's variance", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
for i, qq in enumerate(EXPQ9):
    ax.plot(HZ, Swc.loc[qq].values, marker="o", ms=3, lw=0.9, color=PAL[(i + 1) % len(PAL)], label=qq)
ax.plot(HZ, [Swc_p[h] for h in HZ], marker="s", lw=2.2, color="black", label="pooled (worst case)")
ax.axhline(THR, color=GRAY, ls="--", lw=1.2)
ax.axvline(DEC_H, color=GRAY, ls=":", lw=1)
ax.text(24, THR, "1% rule line ", ha="right", va="bottom", fontsize=8, color=GRAY)
ax.set_yscale("log"); ax.set_xticks(HZ)
ax.set_xlabel("return horizon h (hours); dotted = decision horizon 4h")
ax.set_ylabel("bounce share 2c²/Var(r_h), worst case")
ax.set_title(f"Worst-case bounce share at 4h stays under 1% in {q_wc_ok} of 6 quarters; it shrinks as h grows "
             f"(2c² is fixed, Var grows)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=7, ncol=4)

ax = axes[2]
for i, L in enumerate((1, 2, 3)):
    ax.bar(np.arange(len(EXPQ9)) + (i - 1) * 0.26, At[L].values, width=0.26, color=PAL[i * 2 + 1], label=f"lag {L}")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(np.arange(len(EXPQ9))); ax.set_xticklabels(EXPQ9)
ax.set_ylabel("Spearman ACF of r5")
ax.set_title(f"Context: 5-min return autocorrelation, pooled lag1 {acf_pool[1]:+.3f} / lag2 {acf_pool[2]:+.3f} / "
             f"lag3 {acf_pool[3]:+.3f}; mechanical share of cell_08's k=+1 dip ≈ {mech / C08_K1:.0%}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

fig.tight_layout()
p9 = cellplot(fig, 9, "d3_roll_bounce_trade_prints")
print("\nplot ->", p9)
