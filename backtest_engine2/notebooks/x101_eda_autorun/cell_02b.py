# ---------------------------------------------------------------------------------------------
# Cell 02b — REDIRECT after C1b's refutation. Rule pre-committed in cell_02b_rule.md.
#
# C1b is REFUTED (cell_02, criterion (b): PIT-clean half-spread positive on 38.52% of C1's hours).
# THAT VERDICT STANDS. This cell cannot and does not change it — pre-declared in the rule file.
#
# Sub-claim C1b-i (NEW): the 61.5% shortfall is the Abdi-Ranaldo estimator returning a DEGENERATE
# EXACT ZERO on bars that are present, not an absence of input bars.
#
# Test: flag-count classification of clipped bars (skill-14c Step-2 menu row "Outliers exist beyond
# data_clamp -> run-length of clipped bars; gap detection; flag-count summaries").
#
# Reuses the live kernel state from cell_02: px, hb, C1_HOURS, N, hp, sp, SPREAD_WIN, blocks.
# NO NEW DATA IS READ -> no new ACCESS_LOG row is owed. TRAIN bound untouched.
# ---------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from backtest.costs import spread_source as ss

print("=" * 100)
print("CELL 02b — C1b-i: is the missing cost side ABSENT INPUT, or a DEGENERATE ESTIMATOR?")
print("   (C1b stands REFUTED. This cell is pre-declared unable to change that.)")
print("=" * 100)

for v in ("px", "hb", "C1_HOURS", "hp"):
    assert v in dir(), f"kernel lost {v}; rerun cell_02 first"
print(f"\nkernel state from cell_02 is live: {len(px):,} 1-min bars, {len(hb):,} hourly bars, "
      f"N={len(C1_HOURS):,}")

# --- 1. rebuild the estimate WITHOUT the >0 filter, and expose the clipping directly -------------
eta = (np.log(hb["high"]) + np.log(hb["low"])) / 2.0
x = 4.0 * (np.log(hb["close"]) - eta) * (np.log(hb["close"]) - eta.shift(-1))   # AR per-bar term
minp = max(2, SPREAD_WIN // 2)
xbar = x.rolling(SPREAD_WIN, min_periods=minp).mean()          # rolling mean BEFORE the clip
s2 = xbar.clip(lower=0.0)
raw = np.sqrt(s2) * 1e4 / 2.0                                   # half-spread bp, UNFILTERED
raw = raw.shift(1)                                              # same 1h knowability lag as cell_02

# agree with cell_02's own path, so this is the same object and not a lookalike
chk = ss.estimate(hb[["high"]].rename(columns={"high": "BTC"}),
                  hb[["low"]].rename(columns={"low": "BTC"}),
                  hb[["close"]].rename(columns={"close": "BTC"}),
                  method="abdi_ranaldo", window=SPREAD_WIN)["BTC"].shift(1)
ok = raw.notna() & chk.notna()
print(f"hand-rolled AR reproduces spread_source.estimate exactly on {ok.sum():,} bars: "
      f"{np.allclose(raw[ok], chk[ok])}")

print(f"\nInput-grid health (excludes world A on its own evidence, not by subtraction):")
hgrid = pd.date_range(hb.index.min(), hb.index.max(), freq="1h")
print(f"  hourly bars built from the 1-min prints : {len(hb):,} of {len(hgrid):,} grid hours "
      f"= {len(hb)/len(hgrid):.4%}")
print(f"  per-bar AR terms x_t computed           : {int(x.notna().sum()):,}")
print(f"  share of x_t that are NEGATIVE          : {float((x.dropna() < 0).mean()):.4%}   "
      f"<- the mechanical driver of the clipping")
print(f"  rolling means xbar that are <= 0        : {float((xbar.dropna() <= 0).mean()):.4%} of "
      f"{int(xbar.notna().sum()):,} defined windows")

# --- 2. the three-way classification on exactly C1's hours ---------------------------------------
r = raw.reindex(C1_HOURS)
cls = pd.Series(np.where(r.isna(), "NaN (window short - input absent)",
                np.where(r.values == 0.0, "== 0 (clipped - estimator degenerate)",
                         "> 0 (positive estimate)")), index=C1_HOURS)
cnt = cls.value_counts()
M = int(N - (r > 0).sum())
print(f"\nClassification of ALL {N:,} of C1's hours on the UNFILTERED estimate:")
for k in ["> 0 (positive estimate)", "== 0 (clipped - estimator degenerate)",
          "NaN (window short - input absent)"]:
    c = int(cnt.get(k, 0))
    print(f"   {k:<42} {c:>8,}   {c/N:>8.4%}")
n_zero = int(cnt.get("== 0 (clipped - estimator degenerate)", 0))
n_nan = int(cnt.get("NaN (window short - input absent)", 0))
print(f"\n   of the M = {M:,} non-positive hours: clipped-zero {n_zero:,} = {n_zero/M:.4%}, "
      f"NaN {n_nan:,} = {n_nan/M:.4%}")

# longest run of consecutive clipped hours — the menu row's "run-length of clipped bars"
z = (r.fillna(-1).values == 0.0).astype(int)
run, best = 0, 0
for v in z:
    run = run + 1 if v else 0
    best = max(best, run)
print(f"   longest unbroken run of clipped-zero hours : {best:,} hours ({best/24:.1f} days)")

# --- 3. tick-size plausibility of the survivors (pre-committed 20x rule) --------------------------
med_px = float(px["close"].median())
tick_half_bp = 0.05 / med_px * 1e4          # 0.10 USDT tick -> narrowest possible HALF-spread
surv_med = float(hp.median())
ratio = surv_med / tick_half_bp
print(f"\nTick-size plausibility of the {int((r>0).sum()):,} surviving positive estimates:")
print(f"   median BTCUSDT price over TRAIN slice   : {med_px:,.2f} USDT")
print(f"   one-tick (0.10 USDT) HALF-spread floor  : {tick_half_bp:.5f} bp  "
       f"(the narrowest book physically quotable)")
print(f"   surviving median half-spread            : {surv_med:.4f} bp  "
       f"= {ratio:,.0f}x the floor, i.e. a book ~{surv_med/1e4*med_px*2:,.0f} USDT wide")
credible = ratio <= 20.0
print(f"   pre-committed rule: usable only if <= 20x the floor  -> {credible}")

# --- 4. the pre-committed rule, evaluated mechanically -------------------------------------------
sup = (n_zero / M) >= 0.95
ref = (n_nan / M) >= 0.95
verdict = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")
print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_02b_rule.md), evaluated:")
print(f"  SUPPORTED if >= 95% of the M={M:,} non-positive hours are CLIPPED ZERO .. "
      f"{n_zero/M:.4%}  -> {sup}")
print(f"  REFUTED   if >= 95% of them are NaN ..................................... "
      f"{n_nan/M:.4%}  -> {ref}")
print(f"\n  VERDICT ON C1b-i: {verdict}")
print(f"  survivors usable as a cost measurement (<=20x tick floor): {credible}")
print(f"\n  C1b ITSELF: still REFUTED. Unchanged by this cell, as pre-declared.")
print("=" * 100)

# --- plot ----------------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.2))

ax = axes[0]
order = ["> 0 (positive estimate)", "== 0 (clipped - estimator degenerate)",
         "NaN (window short - input absent)"]
vals = [int(cnt.get(k, 0)) for k in order]
cols = [PAL[0], PAL[7], GRAY]
b = ax.barh([o.split(" (")[0] for o in order], vals, color=cols, height=0.55)
for i, v in enumerate(vals):
    ax.text(v + N * 0.01, i, f"{v:,}  ({v/N:.2%})", va="center", fontsize=10)
ax.set_xlim(0, N * 1.22); ax.set_xlabel("hours (of C1's 14,633)")
ax.set_title(f"The cost side is not missing — it is CLIPPED: {n_zero:,} of C1's hours "
             f"({n_zero/N:.1%}) carry an exact-zero Abdi-Ranaldo estimate on a full input window",
             loc="left")

ax = axes[1]
g = pd.date_range(C1_HOURS.min(), C1_HOURS.max(), freq="1h")
rg = raw.reindex(g)
ax.plot(g, rg.values, lw=0.5, color=PAL[0])
ax.fill_between(g, 0, rg.max() * 1.05, where=(rg.values == 0.0), color=PAL[7], alpha=0.30,
                step="mid", label="clipped to exactly 0")
ax.axhline(tick_half_bp, color=PAL[1], lw=1.4, ls="--",
           label=f"one-tick floor {tick_half_bp:.4f} bp")
ax.set_yscale("symlog", linthresh=1e-3); ax.set_ylabel("half-spread (bp, symlog)")
ax.set_title(f"Where it is not zero it is absurd: the positive estimates sit {ratio:,.0f}x the "
             f"narrowest quotable book, so their {surv_med:.2f} bp median is the estimator's own "
             f"positive noise", loc="left")
ax.legend(frameon=False, fontsize=9, loc="upper right")

ax = axes[2]
xx = x.dropna()
ax.hist(np.clip(xx.values, xx.quantile(.001), xx.quantile(.999)), bins=140,
        color=PAL[0], alpha=0.85)
ax.axvline(0, color=PAL[7], lw=1.6, ls="--")
ax.set_yscale("log"); ax.set_xlabel("per-bar Abdi-Ranaldo term  x_t  (0.1-99.9 pct, clipped)")
ax.set_ylabel("hourly bars (log)")
ax.set_title(f"Why: {float((x.dropna()<0).mean()):.1%} of the per-bar AR terms are NEGATIVE, so the 168h "
             f"mean lands at or below zero {float((xbar.dropna()<=0).mean()):.0%} of the time — "
             f"the estimator has no signal at this frequency", loc="left")

fig.tight_layout()
p = cellplot(fig, 2, "c1b_i_cost_estimator_degenerate")
print("\nplot ->", p)
