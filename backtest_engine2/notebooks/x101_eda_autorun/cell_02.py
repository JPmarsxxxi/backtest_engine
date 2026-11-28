# ---------------------------------------------------------------------------------------------
# Cell 02 — EDA C1b: do the RETURN side and the COST side exist on the SAME hours C1 licensed?
# Rule pre-committed in cell_02_rule.md (written before this file existed). Do not edit that file.
#
# Sub-claim C1b: the forward-return side and the cost side exist on the same 14,633 usable hours
# C1 found, and every price column's identity (print / bid / ask / mid / indicative) and its
# knowability time are stated before any return is computed on it.
#
# DATA-HYGIENE DECLARATION (full text in cell_02_rule.md, made from provenance not from values):
#   binance_btcusdt_1m/*.parquet o/h/l/c  = TRADE PRINTS, Binance BTCUSDT PERP 1-min klines.
#                                           close = last executed trade in the minute. NOT a mid.
#                                           knowable at the end of the minute.
#   btcusdt_metrics_5m legs               = exchange-published positioning ratios; stamp = END of
#                                           the window; predictive use lags one full 5-min bar.
#   btc_hist_halfspread_hourly.half_bp    = an ESTIMATE (Abdi-Ranaldo, 168h roll) of FTMO's CFD
#                                           spread, scaled by a constant fitted on the file's LAST
#                                           12 MONTHS (post-TRAIN). NOT knowable at its stamp:
#                                           AR's x_t uses bar t+1, and the scalar uses ~2026 data.
#                                           DECLARED UNUSABLE as this hunt's cost, before running.
#                                           Read here for COVERAGE + LEVEL RATIO ONLY.
#   -> There is NO bid/ask on disk for Binance perp, so NO true mid exists. Returns are computed on
#      trade prints, both legs from the SAME series, and standing rule 5's Roll check sizes the
#      bounce that substitution buys us. Criterion (d) of the rule is where that bites.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. The 1-min day-files are selected BY FILENAME so no file
# past the bound is ever opened. Forward returns are TRUNCATED at the bound, never completed past it.
# ---------------------------------------------------------------------------------------------
import os, sys, glob
import numpy as np
import pandas as pd

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import data_hygiene as dh
sys.path.insert(0, r"C:\Users\User\backtest_engine")
from backtest.costs import spread_source as ss

TRAIN_LO = pd.Timestamp("2017-08-18", tz="UTC")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59", tz="UTC")     # SPLITS.md rule 1 — hard bound
WARM_LO  = pd.Timestamp("2020-08-20", tz="UTC")              # 168h warm-up, BACKWARDS, inside TRAIN

RETAIL = "count_long_short_ratio"
TOPPOS = "sum_toptrader_long_short_ratio"
HORIZONS = [1, 2, 3, 4, 6, 8, 12, 24]                        # census grid; NONE is selected here
LAG = pd.Timedelta(minutes=5)                                # cell_01_rule.md's one-5-min-bar lag
SPREAD_WIN = 168                                             # 1 week of hourly bars (estimator's own)

print("=" * 100)
print("CELL 02 — C1b: coverage of the RETURN side and the COST side on exactly C1's hours")
print("=" * 100)

# --- 1. re-derive C1's usable hours from scratch (kernel died after cell 01; assume nothing) -----
mdf = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                      columns=["t", RETAIL, TOPPOS])
mdf["t"] = pd.to_datetime(mdf["t"], utc=True)
mdf = mdf[(mdf["t"] >= TRAIN_LO) & (mdf["t"] <= TRAIN_HI)]
mdf = mdf.sort_values("t").drop_duplicates("t").set_index("t")
h = mdf.resample("1h").last()                       # LAST 5-min obs at/before the hour; no ffill
both = h.dropna()
pos = both[(both[RETAIL] > 0) & (both[TOPPOS] > 0)]
C1_HOURS = pos.index                                # <-- the licensed sample
N = len(C1_HOURS)
print(f"\n[1] C1's licensed sample re-derived: {N:,} usable BTC hourly bars "
      f"({C1_HOURS.min()} -> {C1_HOURS.max()})")
assert N == 14633, f"C1 sample not reproduced: got {N:,}, cell_01 reported 14,633"
print("    reproduces cell_01's 14,633 exactly -> the sample is the same object, not a lookalike")

# C1's four usable blocks, so every loss below can be attributed to an era
mflag = pd.Series(1, index=C1_HOURS).resample("MS").size().reindex(
    pd.date_range(C1_HOURS.min().normalize().replace(day=1),
                  C1_HOURS.max().normalize().replace(day=1), freq="MS"), fill_value=0)
blocks, cur = [], None
for ts, v in mflag.items():
    if v > 0 and cur is None: cur = [ts, ts]
    elif v > 0:               cur[1] = ts
    elif cur is not None:     blocks.append(tuple(cur)); cur = None
if cur is not None: blocks.append(tuple(cur))
print("    blocks:", ", ".join(f"{a:%Y-%m}->{z:%Y-%m} ({int(mflag.loc[a:z].sum()):,}h)"
                               for a, z in blocks))

# --- 2. price side: 1-min trade prints, TRAIN-only BY FILENAME -----------------------------------
files = sorted(glob.glob(os.path.join(ROOT, "data", "binance_btcusdt_1m", "*.parquet")))
sel = [f for f in files
       if "2020-08-20" <= os.path.basename(f)[:10] <= "2023-03-19"]
print(f"\n[2] 1-min day-files on disk: {len(files):,}; "
      f"opened (TRAIN, by filename): {len(sel):,}; "
      f"skipped as past the bound: {sum(1 for f in files if os.path.basename(f)[:10] > '2023-03-19'):,}")
px = pd.concat([pd.read_parquet(f, columns=["open", "high", "low", "close"]) for f in sel])
px.index = pd.to_datetime(px.index, utc=True)
px = px[~px.index.duplicated(keep="first")].sort_index()
px = px[(px.index >= WARM_LO) & (px.index <= TRAIN_HI)]
px = px[(px["close"] > 0) & (px["high"] >= px["low"])]
print(f"    1-min TRADE PRINT bars after TRAIN slice: {len(px):,}  "
       f"({px.index.min()} -> {px.index.max()})")
grid_min = pd.date_range(px.index.min(), px.index.max(), freq="1min")
print(f"    minute grid spans {len(grid_min):,}; missing minutes (venue gaps): "
      f"{len(grid_min) - len(px):,} ({1 - len(px)/len(grid_min):.4%})")
close = px["close"]

# --- 3. return-side census: entry at T+5m, exit at T+5m+H, TRAIN bound binds the EXIT ------------
entry_t = C1_HOURS + LAG
entry_p = close.reindex(entry_t)
has_entry = entry_p.notna().values
print(f"\n[3] RETURN SIDE — entry price = 1-min close at T+00:05 (cell_01's lag, made operational)")
print(f"    hours with a valid entry print : {has_entry.sum():,} / {N:,}  = {has_entry.mean():.4%}")

rows, fwd = [], {}
for H in HORIZONS:
    exit_t = entry_t + pd.Timedelta(hours=H)
    in_train = exit_t <= TRAIN_HI                       # never read past the bound to complete one
    exit_p = pd.Series(np.nan, index=C1_HOURS)
    exit_p.loc[in_train] = close.reindex(exit_t[in_train]).values
    ok = has_entry & exit_p.notna().values
    lost_split = int((~in_train).sum())
    lost_gap = int(N - ok.sum() - lost_split)
    r = pd.Series(np.nan, index=C1_HOURS)
    r[ok] = np.log(exit_p.values[ok]) - np.log(entry_p.values[ok])
    fwd[H] = r
    rows.append(dict(H=H, usable=int(ok.sum()), pct=ok.mean(),
                     lost_split=lost_split, lost_split_pct=lost_split / N,
                     lost_gap=lost_gap, lost_gap_pct=lost_gap / N,
                     sd_bp=float(r.dropna().std() * 1e4)))
cov = pd.DataFrame(rows).set_index("H")
print(f"\n    Forward-return coverage at EVERY censused horizon (none is selected here):")
print(f"    {'H(h)':>5} {'usable':>8} {'% of N':>9} {'lost:split':>11} {'lost:gap':>9} "
      f"{'gap %':>8} {'sd of r (bp)':>13}")
for H, r_ in cov.iterrows():
    print(f"    {H:>5} {int(r_.usable):>8,} {r_.pct:>8.3%} {int(r_.lost_split):>11,} "
          f"{int(r_.lost_gap):>9,} {r_.lost_gap_pct:>7.3%} {r_.sd_bp:>13,.1f}")

# where do the split-losses fall? (era-skew hand-off to C19)
lost24 = C1_HOURS[(entry_t + pd.Timedelta(hours=24)) > TRAIN_HI]
print(f"\n    The H=24h split-losses are {len(lost24)} contiguous hours at the RIGHT TRAIN EDGE: "
      f"{lost24.min() if len(lost24) else '-'} -> {lost24.max() if len(lost24) else '-'}")
print(f"    -> a single tail slice of block B{len(blocks)}, not a scatter. Hand to C19; too small to matter here.")

# --- 4. cost side A: PIT-clean Binance half-spread, TRAIN-only, unscaled, knowability-lagged -----
hb = px.resample("1h").agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).dropna()
est = ss.estimate(hb[["high"]].rename(columns={"high": "BTC"}),
                  hb[["low"]].rename(columns={"low": "BTC"}),
                  hb[["close"]].rename(columns={"close": "BTC"}),
                  method="abdi_ranaldo", window=SPREAD_WIN)["BTC"]
est = est.replace([np.inf, -np.inf], np.nan)
half_pit = est.shift(1)              # AR's x_t uses bar t+1 -> lag 1h so the stamp is knowable
half_pit = half_pit[half_pit > 0]
hp = half_pit.reindex(C1_HOURS)
has_cost = hp.notna().values
print(f"\n[4] COST SIDE (operative) — PIT-clean Binance half-spread: Abdi-Ranaldo on TRAIN-ONLY")
print(f"    1m->1h bars, {SPREAD_WIN}h trailing window, UNSCALED, lagged 1h for knowability.")
print(f"    hours with a value : {has_cost.sum():,} / {N:,} = {has_cost.mean():.4%}")
print(f"    half-spread bp  q10/q50/q90 : "
      f"{hp.quantile(.10):.4f} / {hp.quantile(.50):.4f} / {hp.quantile(.90):.4f}"
      f"   -> round trip median {2*hp.quantile(.50):.4f} bp")

# --- 5. cost side B: the SHIPPED artifact — coverage + level ratio ONLY (declared unusable) ------
shp = pd.read_parquet(os.path.join(ROOT, "data", "btc_hist_halfspread_hourly.parquet"))
shp.index = pd.to_datetime(shp.index, utc=True)
shp = shp[(shp.index >= TRAIN_LO) & (shp.index <= TRAIN_HI)]["half_bp"]
sp = shp.reindex(C1_HOURS)
print(f"\n[5] COST SIDE (shipped artifact, DECLARED UNUSABLE before running — coverage/ratio only)")
print(f"    btc_hist_halfspread_hourly.parquet rows inside TRAIN : {len(shp):,}")
print(f"    hours with a value : {sp.notna().sum():,} / {N:,} = {sp.notna().mean():.4%}")
print(f"    its median on C1's hours : {sp.median():.4f} bp   vs PIT-clean Binance "
      f"{hp.median():.4f} bp   -> ratio {sp.median()/hp.median():.3f}x")
print(f"    that ratio IS the FTMO-scaling + post-TRAIN-anchor defect, now on the record.")

# --- 6. Roll (1984) bounce check — can trade prints stand in for the mid we do not have? ---------
print(f"\n[6] ROLL (1984) embedded half-spread — data-hygiene standing rule 5.")
print(f"    Tests: can TRADE PRINTS stand in for the MID that does not exist on disk?")
roll = {}
for lab, s in [("1-min", close),
               ("5-min", close.resample("5min").last().dropna()),
               ("1-hour", close.resample("1h").last().dropna())]:
    roll[lab] = dh.roll_effective_spread(s)
    v = roll[lab]
    print(f"      {lab:>7} sampling : {('%.3f bp' % v) if np.isfinite(v) else 'n/a (cov>=0)':>16}   n={len(s):,}")
roll_h = roll["1-hour"]
roll_h_val = 0.0 if not np.isfinite(roll_h) else roll_h
print(f"    hourly return sd for scale (H=1h) : {cov.loc[1,'sd_bp']:,.1f} bp "
      f"-> bounce is {roll_h_val/cov.loc[1,'sd_bp']:.4%} of it")

# --- 7. the pre-committed rule, evaluated mechanically -------------------------------------------
c_a = (has_entry.mean() >= 0.95) and (cov.loc[1, "pct"] >= 0.95)
c_b = has_cost.mean() >= 0.95
c_c = cov.loc[24, "lost_gap_pct"] < 0.01
c_d = roll_h_val < 5.0
sup = c_a and c_b and c_c and c_d
r_a = has_entry.mean() < 0.60
r_b = has_cost.mean() < 0.60
r_c = cov.loc[24, "lost_gap_pct"] > 0.20
r_d = roll_h_val >= 25.0
ref = r_a or r_b or r_c or r_d
verdict = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")

print("\n" + "=" * 100)
print("PRE-COMMITTED RULE (cell_02_rule.md), evaluated:")
print(f"  (a) entry-price coverage >= 95% .............. {has_entry.mean():.4%}  -> {has_entry.mean()>=0.95}")
print(f"  (a) H=1h forward coverage >= 95% ............. {cov.loc[1,'pct']:.4%}  -> {cov.loc[1,'pct']>=0.95}")
print(f"  (b) PIT-clean half-spread coverage >= 95% .... {has_cost.mean():.4%}  -> {c_b}")
print(f"  (c) H=24h loss to IN-TRAIN price gaps < 1% ... {cov.loc[24,'lost_gap_pct']:.4%}  -> {c_c}")
print(f"  (d) Roll half-spread on HOURLY closes < 5bp .. {roll_h_val:.3f} bp  -> {c_d}")
print(f"\n  VERDICT ON C1b: {verdict}")
print("=" * 100)

# --- plot ---------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.2),
                         gridspec_kw={"height_ratios": [1.0, 1.0, 1.0]})

ax = axes[0]
xs = np.arange(len(cov))
ax.bar(xs, cov["pct"] * 100, color=PAL[0], label="usable (entry + exit, in TRAIN)")
ax.bar(xs, cov["lost_split_pct"] * 100, bottom=cov["pct"] * 100, color=PAL[5],
       label="lost: exit would cross the TRAIN bound")
ax.bar(xs, cov["lost_gap_pct"] * 100, bottom=(cov["pct"] + cov["lost_split_pct"]) * 100,
       color=PAL[7], label="lost: in-TRAIN price gap")
ax.set_xticks(xs); ax.set_xticklabels([f"{h}h" for h in cov.index])
ax.set_ylim(min(95, cov["pct"].min() * 100 - 0.5), 100.05)
ax.set_ylabel("% of C1's 14,633 hours")
ax.set_title(f"The return side survives C1's sample almost intact: {cov.loc[1,'pct']:.2%} at 1h, "
             f"{cov.loc[24,'pct']:.2%} at 24h — worst-case attrition {1-cov['pct'].min():.2%}, "
             f"{int(cov.loc[24,'lost_gap'])} h of venue gaps + {int(cov.loc[24,'lost_split'])} h at "
             f"the TRAIN bound", loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower left")

ax = axes[1]
g = pd.date_range(C1_HOURS.min(), C1_HOURS.max(), freq="1h")
ax.plot(g, hp.reindex(g).values, lw=0.6, color=PAL[0],
        label=f"PIT-clean Binance (median {hp.median():.3f} bp)")
ax.plot(g, sp.reindex(g).values, lw=0.6, color=PAL[7], alpha=0.85,
        label=f"shipped FTMO-scaled artifact (median {sp.median():.3f} bp)")
ax.set_yscale("log"); ax.set_ylabel("half-spread (bp, log)")
ax.set_title(f"The shipped cost file sits {sp.median()/hp.median():.2f}x the PIT-clean Binance "
             f"estimate — wrong venue, and its scalar was fitted on post-TRAIN data", loc="left")
ax.legend(frameon=False, fontsize=9, loc="upper right")

ax = axes[2]
labs = list(roll.keys()); vals = [0.0 if not np.isfinite(roll[k]) else roll[k] for k in labs]
ax.bar(labs, vals, color=[PAL[1] if v < 5 else PAL[7] for v in vals], width=0.55)
ax.axhline(5.0, color=GRAY, ls="--", lw=1.2)
ax.text(2.42, 5.0, "rule (d) threshold 5 bp ", va="bottom", ha="right", fontsize=9, color=GRAY)
for i, v in enumerate(vals):
    ax.text(i, v, f"  {v:.3f} bp" + ("  (cov>=0: no bounce detected)" if not np.isfinite(roll[labs[i]]) else ""),
            va="bottom", ha="center", fontsize=9)
ax.set_ylabel("Roll embedded half-spread (bp)")
ax.set_title(f"Bid-ask bounce in the trade prints is {roll_h_val:.3f} bp at hourly sampling — "
             f"{roll_h_val/cov.loc[1,'sd_bp']:.2%} of the {cov.loc[1,'sd_bp']:,.0f} bp hourly return sd, "
             f"so prints can stand in for the missing mid", loc="left")

fig.tight_layout()
p = cellplot(fig, 2, "c1b_return_and_cost_coverage")
print("\nplot ->", p)
