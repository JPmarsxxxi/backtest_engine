# ---------------------------------------------------------------------------------------------
# Cell 07 — EDA C9: are the two legs opposite sides of the same book?
# Rule pre-committed in cell_07_rule.md (written before this file existed). Do not edit that file.
#
# C9: when retail's account L/S ratio (R = count_long_short_ratio) rises, the top traders' position
# L/S ratio (T = sum_toptrader_long_short_ratio) falls.
# Test: Spearman(Δ_k log R, Δ_k log T) on contemporaneous CHANGES, per calendar quarter first, then
# pooled; k in {5m, 1h, 4h, 24h}; non-overlapping pairs; BTC decides at k=1h; ETH context only.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. Slice applied at read. No price / return / mid / cost read.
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
RETAIL = "count_long_short_ratio"
TOPPOS = "sum_toptrader_long_short_ratio"
KS = ["5m", "1h", "4h", "24h"]
QMIN = 300


def load_train(fname):
    df = pd.read_parquet(os.path.join(ROOT, "data", fname), columns=["t", RETAIL, TOPPOS])
    df["t"] = pd.to_datetime(df["t"])
    df = df[(df["t"] >= TRAIN_LO) & (df["t"] <= TRAIN_HI)].copy()
    df = df.sort_values("t").drop_duplicates("t").set_index("t")
    assert df.index.max() <= TRAIN_HI
    return df


def usable(frame):
    ok = frame[RETAIL].notna() & frame[TOPPOS].notna() & (frame[RETAIL] > 0) & (frame[TOPPOS] > 0)
    u = frame[ok]
    return pd.DataFrame({"lr": np.log(u[RETAIL].values), "lt": np.log(u[TOPPOS].values)}, index=u.index)


def change_pairs(df5):
    """Non-overlapping contemporaneous changes for every k. Pairs with an unusable endpoint dropped."""
    out = {}
    # 5m: consecutive native stamps exactly 5 minutes apart
    u5 = usable(df5)
    g5 = u5.reindex(pd.date_range(u5.index.min(), u5.index.max(), freq="5min"))
    d5 = (g5 - g5.shift(1)).dropna()
    out["5m"] = d5
    # hourly = LAST 5-min obs per hour bin, then both legs > 0 (cell_01's definition)
    h = df5[[RETAIL, TOPPOS]].resample("1h").last()
    uh = usable(h)
    gh = uh.reindex(pd.date_range(uh.index.min(), uh.index.max(), freq="1h"))
    for k, n in [("1h", 1), ("4h", 4), ("24h", 24)]:
        d = gh - gh.shift(n)                          # backward difference: x[t] - x[t-k]
        anchor = (d.index.hour % n) == 0              # non-overlapping, UTC-anchored
        out[k] = d[anchor].dropna()
    return out, uh


def rho(d):
    if len(d) < 30:
        return np.nan
    return float(stats.spearmanr(d["lr"].values, d["lt"].values).statistic)


print("=" * 100)
print("CELL 07 — C9: do retail (R) and top-trader position (T) ratios move AGAINST each other?")
print("=" * 100)

R = {}
for sym, fname in [("BTCUSDT", "btcusdt_metrics_5m.parquet"), ("ETHUSDT", "ethusdt_metrics_5m.parquet")]:
    df5 = load_train(fname)
    pairs, uh = change_pairs(df5)
    r = {"pairs": pairs, "uh": uh, "range": (df5.index.min(), df5.index.max())}
    if sym == "BTCUSDT":
        assert len(uh) == 14633, f"C1 licensed-hour set not reproduced: {len(uh)}"
    print(f"\n--- {sym} --- read {r['range'][0]} -> {r['range'][1]}; usable hourly stamps {len(uh):,}")

    # staleness guard (pre-declared): share of exactly-zero changes per leg per k
    r["stale"] = {}
    print("  staleness (share of exactly-zero changes)   k :   R leg    T leg    n pairs   STALE?")
    for k in KS:
        d = pairs[k]
        zr, zt = float((d["lr"] == 0).mean()), float((d["lt"] == 0).mean())
        r["stale"][k] = (zr > 0.5) or (zt > 0.5)
        print(f"  {'':44s}{k:>3s} : {zr:7.4f}  {zt:7.4f}  {len(d):8,d}   {r['stale'][k]}")

    # ---- DECAY-FIRST: quarter table BEFORE any pooled number ----
    d1 = pairs["1h"]
    q = d1.index.to_period("Q")
    lv = uh.copy(); lvq = lv.index.to_period("Q")
    rows = []
    for per in sorted(set(q)):
        dq = d1[q == per]
        lq = lv[lvq == per]
        rows.append({"quarter": str(per), "n_1h": len(dq), "rho_1h_chg": rho(dq),
                     "rho_level": float(stats.spearmanr(lq["lr"], lq["lt"]).statistic) if len(lq) >= 30 else np.nan,
                     "populated": len(dq) >= QMIN})
    qt = pd.DataFrame(rows)
    r["qt"] = qt
    print("\n  QUARTER TABLE (read first).  rho_1h_chg = Spearman(dlogR, dlogT), 1h non-overlapping;"
          " rho_level = context only")
    print(qt.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # ---- then pooled, full k sweep, changes + level context ----
    r["rho_k"] = {k: rho(pairs[k]) for k in KS}
    r["pear_k"] = {k: float(np.corrcoef(pairs[k]["lr"], pairs[k]["lt"])[0, 1]) for k in KS}
    u5 = usable(df5)
    r["lvl_5m"] = float(stats.spearmanr(u5["lr"], u5["lt"]).statistic)
    r["lvl_1h"] = float(stats.spearmanr(uh["lr"], uh["lt"]).statistic)
    print("\n  POOLED, full sweep (changes decide at k=1h; every k reported, none selected):")
    for k in KS:
        n = len(pairs[k]); rk = r["rho_k"][k]
        z = np.arctanh(rk); se = 1 / np.sqrt(max(n - 3, 1))
        print(f"    k={k:>3s}  n={n:8,d}  Spearman {rk:+.4f}  [naive 95% {np.tanh(z-1.96*se):+.4f},"
              f" {np.tanh(z+1.96*se):+.4f}]  Pearson {r['pear_k'][k]:+.4f}")
    print(f"    LEVEL context: Spearman(logR, logT) 5m {r['lvl_5m']:+.4f}   1h {r['lvl_1h']:+.4f}")
    R[sym] = r

# ---- the pre-committed rule, BTC only ----
b = R["BTCUSDT"]
pop = b["qt"][b["qt"]["populated"]]
n_pop = len(pop)
neg_share = float((pop["rho_1h_chg"] < 0).mean()) if n_pop else np.nan
r1 = b["rho_k"]["1h"]
nonstale = [k for k in KS if not b["stale"][k]]
all_neg = all(b["rho_k"][k] < 0 for k in nonstale)

sup = (r1 <= -0.10) and (neg_share >= 0.75) and all_neg
ref = (r1 >= -0.03) or (neg_share < 0.50)
if n_pop < 3:
    verdict = "INCONCLUSIVE (withheld: < 3 populated quarters)"
else:
    verdict = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_07_rule.md), BTCUSDT:")
print(f"  populated quarters (>= {QMIN} 1h pairs): {n_pop}")
print(f"  (a) pooled rho_1h                = {r1:+.4f}   SUP <= -0.10: {r1 <= -0.10}   REF >= -0.03: {r1 >= -0.03}")
print(f"  (b) share of populated qtrs < 0  = {neg_share:.4f}   SUP >= 0.75: {neg_share >= 0.75}   REF < 0.50: {neg_share < 0.50}")
print(f"  (c) rho_k < 0 at every non-stale k {nonstale}: {all_neg}   "
      + "  ".join(f"{k}:{b['rho_k'][k]:+.4f}" for k in KS))
print(f"\n  VERDICT ON C9: {verdict}")
print("=" * 100)

# ---- plot ----
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.5), gridspec_kw={"height_ratios": [1.15, 0.9, 1.0]})

ax = axes[0]
qb, qe = b["qt"], R["ETHUSDT"]["qt"]
allq = sorted(set(qb["quarter"]) | set(qe["quarter"]))
x = np.arange(len(allq))
vb = qb.set_index("quarter").reindex(allq)
ve = qe.set_index("quarter").reindex(allq)
ax.bar(x - 0.2, vb["rho_1h_chg"].values, width=0.4, color=PAL[0], label="BTCUSDT (decides)")
ax.bar(x + 0.2, ve["rho_1h_chg"].values, width=0.4, color=PAL[1], alpha=0.8, label="ETHUSDT (context)")
for i, qq in enumerate(allq):
    if qq in set(qb["quarter"]) and not bool(vb.loc[qq, "populated"]):
        ax.text(i - 0.2, 0, "thin", fontsize=7, color=GRAY, ha="center", va="bottom", rotation=90)
ax.axhline(0, color=GRAY, lw=0.8)
ax.axhline(-0.10, color=DIV[0] if isinstance(DIV, (list, tuple)) else GRAY, lw=0.8, ls="--")
ax.axhline(-0.03, color=GRAY, lw=0.8, ls=":")
ax.set_xticks(x); ax.set_xticklabels(allq, rotation=45, fontsize=8)
ax.set_ylabel("Spearman(dlogR, dlogT), 1h")
ax.set_title(f"C9 {verdict.split(' ')[0]}: hourly changes in retail vs top-trader ratio, BTC pooled "
             f"{r1:+.3f}; negative in {neg_share:.0%} of {n_pop} populated quarters", loc="left")
ax.legend(frameon=False, fontsize=9, loc="best")

ax = axes[1]
xs = np.arange(len(KS))
ax.bar(xs - 0.2, [b["rho_k"][k] for k in KS], width=0.4, color=PAL[0], label="BTC changes")
ax.bar(xs + 0.2, [R["ETHUSDT"]["rho_k"][k] for k in KS], width=0.4, color=PAL[1], alpha=0.8, label="ETH changes")
ax.axhline(0, color=GRAY, lw=0.8)
ax.axhline(b["lvl_1h"], color=PAL[0], lw=1.0, ls="--", label=f"BTC level 1h {b['lvl_1h']:+.3f} (context)")
ax.axhline(R["ETHUSDT"]["lvl_1h"], color=PAL[1], lw=1.0, ls="--",
           label=f"ETH level 1h {R['ETHUSDT']['lvl_1h']:+.3f} (context)")
ax.set_xticks(xs); ax.set_xticklabels([f"k={k}" for k in KS])
ax.set_ylabel("pooled Spearman")
ax.set_title("Full frequency sweep, none selected: sign of the change correlation at every k", loc="left")
ax.legend(frameon=False, fontsize=8, loc="best", ncol=2)

ax = axes[2]
d1 = b["pairs"]["1h"]
lim = np.nanpercentile(np.abs(np.r_[d1["lr"].values, d1["lt"].values]), 99.5)
hb = ax.hexbin(d1["lr"], d1["lt"], gridsize=70, bins="log", cmap="Blues",
               extent=(-lim, lim, -lim, lim), mincnt=1)
ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
ax.set_xlabel("dlog R (retail account L/S), 1h"); ax.set_ylabel("dlog T (top-trader position L/S), 1h")
ax.set_title(f"BTC 1h changes, n={len(d1):,}: Spearman {r1:+.3f}, Pearson {b['pear_k']['1h']:+.3f}",
             loc="left")
fig.colorbar(hb, ax=ax, label="log10 count")

fig.tight_layout()
p = cellplot(fig, 7, "c9_legs_opposite_sides")
print("\nplot ->", p)
