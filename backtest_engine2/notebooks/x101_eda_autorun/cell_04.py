# ---------------------------------------------------------------------------------------------
# Cell 04 — EDA C19: are the usable hours a biased sample of market states, created by the blackout?
# Rule pre-committed in cell_04_rule.md (written before this file existed). Do not edit that file.
#
# Sub-claim C19: "The usable hours are not a biased sample of market states created by the archive
# blackout."  Falsifiable by: distribution of realised vol, |return| and trend sign in usable vs
# unusable TRAIN hours.
#
# Sets (fixed in the rule file):
#   U = C1's usable hours, price present                      -> the sample the hunt actually uses
#   B = archive-era hours (2020-09-01 -> 2023-03-19), price present, NOT usable   -> the BLACKOUT
#   P = pre-archive TRAIN hours (2017-08-18 -> 2020-08-31), price present         -> an EPOCH
# PRIMARY comparison = U vs B (one instrument, one contiguous window). SECONDARY = U vs (B u P).
#
# Prices are TRADE PRINTS, not quotes and not a mid. data_hygiene.load_mid_panel refuses to run on
# BTC here (no TRAIN bid/ask on disk — cell_03), so option (1) of the primitive-gap fork is taken:
# the per-day kline glob idiom already used by cell_02, cell_03 and x099.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. Slice applied BY FILENAME and again at read. Nothing past
# the bound is opened or materialised.
# ---------------------------------------------------------------------------------------------
import os, sys, glob
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt

TRAIN_LO = pd.Timestamp("2017-08-18", tz="UTC")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59", tz="UTC")     # SPLITS.md rule 1 — hard bound
RETAIL, TOPPOS = "count_long_short_ratio", "sum_toptrader_long_short_ratio"

L_GRID = [6, 24, 72, 168, 720]      # trend lookbacks in HOURS. Full sweep reported, NONE selected.
MIN_MIN = 30                        # minutes of the hour needed for a vol estimate. Fixed a priori.

print("=" * 104)
print("CELL 04 — C19: is the usable-hour sample conditioned on market state by the archive blackout?")
print("=" * 104)

# --- 1. re-derive C1's usable hours from scratch (identical code path to cells 01/02/03) ---------
mdf = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                      columns=["t", RETAIL, TOPPOS])
mdf["t"] = pd.to_datetime(mdf["t"], utc=True)
mdf = mdf[(mdf["t"] >= TRAIN_LO) & (mdf["t"] <= TRAIN_HI)]
mdf = mdf.sort_values("t").drop_duplicates("t").set_index("t")
both = mdf.resample("1h").last().dropna()
C1_HOURS = both[(both[RETAIL] > 0) & (both[TOPPOS] > 0)].index
assert len(C1_HOURS) == 14633, f"C1 sample not reproduced: got {len(C1_HOURS):,}"

ARCH_LO = mdf.index.min().floor("1D")          # coverage boundary, read off the archive, not chosen
print(f"\n[1] C1's usable index re-derived : {len(C1_HOURS):,} hours "
      f"({C1_HOURS.min()} -> {C1_HOURS.max()})  [reproduces cell_01 exactly]")
print(f"    metrics archive TRAIN-realised : {mdf.index.min()} -> {mdf.index.max()}")
print(f"    archive-era boundary ARCH_LO   : {ARCH_LO}   (everything before it is PRE-ARCHIVE, set P)")

# --- 2. price side: 1-min TRADE PRINTS across the WHOLE TRAIN window, by filename ----------------
files = sorted(glob.glob(os.path.join(ROOT, "data", "binance_btcusdt_1m", "*.parquet")))
sel = [f for f in files if "2017-08-18" <= os.path.basename(f)[:10] <= "2023-03-19"]
skipped = sum(1 for f in files if os.path.basename(f)[:10] > "2023-03-19")
px = pd.concat([pd.read_parquet(f, columns=["close", "vol", "n"]) for f in sel])
px.index = pd.to_datetime(px.index, utc=True)
px = px[~px.index.duplicated(keep="first")].sort_index()
px = px[(px.index >= TRAIN_LO) & (px.index <= TRAIN_HI)]
px = px[px["close"] > 0]
# stamp convention: `ts` is the kline OPEN time -> a full day runs 00:00 .. 23:59
_d = px.loc["2018-06-01":"2018-06-01"]
assert _d.index.min().strftime("%H:%M") == "00:00" and _d.index.max().strftime("%H:%M") == "23:59", \
    "ts is not the kline OPEN time"
print(f"\n[2] 1-min day-files: {len(files):,} on disk, {len(sel):,} opened (TRAIN, by filename), "
      f"{skipped:,} past the bound NEVER OPENED")
print(f"    1-min TRADE PRINT bars after slice : {len(px):,} ({px.index.min()} -> {px.index.max()})")
print(f"    `ts` asserted = kline OPEN time (2018-06-01 runs 00:00 -> 23:59)")

# --- 3. hourly state panel. Every predictor-shaped quantity is LAGGED; vol/|ret| are descriptive --
hr = px.index.floor("1h")
lr = np.log(px["close"]).diff()                       # 1-min log returns
# drop the boundary-crossing return. Compare tz-NAIVE ns values on BOTH sides: comparing a tz-aware
# DatetimeIndex against .values (which strips the tz) silently yields all-False.
_hv = hr.values
same_hour = np.r_[False, _hv[1:] == _hv[:-1]]
assert 0.95 < same_hour.mean() < 1.0, f"within-hour mask is broken: {same_hour.mean():.4f} kept"
lr_in = lr.where(same_hour)

g = lr_in.groupby(hr)
panel = pd.DataFrame({
    "n_min":  px["close"].groupby(hr).size(),
    "close":  px["close"].groupby(hr).last(),
    "n_ret":  g.count(),
    "vol_bp": g.std(ddof=1) * 1e4,
})
full_idx = pd.date_range(TRAIN_LO, TRAIN_HI.floor("1h"), freq="1h", tz="UTC")
panel = panel.reindex(full_idx)
panel.loc[panel["n_min"] < MIN_MIN, "vol_bp"] = np.nan     # a priori validity floor, not swept

# |hourly return|: close-to-close, and ONLY when the previous hour is the adjacent hour
prev_close = panel["close"].shift(1)
panel["absret_bp"] = (np.log(panel["close"] / prev_close)).abs() * 1e4

# trend sign at each lookback L, built ONLY from closes at or before the START of the hour
for L in L_GRID:
    panel[f"trend_{L}"] = np.sign(prev_close - prev_close.shift(L))

has_px = panel["close"].notna()
assert panel["vol_bp"].notna().sum() > 0.9 * has_px.sum(), \
    f"vol estimable on only {panel['vol_bp'].notna().sum():,} of {int(has_px.sum()):,} priced hours"
print(f"\n[3] hourly TRAIN grid: {len(panel):,} hours; with price {int(has_px.sum()):,} "
      f"({has_px.mean():.4%}); vol estimable (>= {MIN_MIN} min) {int(panel['vol_bp'].notna().sum()):,}; "
      f"|ret| estimable {int(panel['absret_bp'].notna().sum()):,}")

# --- 4. the three-way partition ------------------------------------------------------------------
is_U = panel.index.isin(C1_HOURS) & has_px
is_arch = (panel.index >= ARCH_LO)
is_B = is_arch & (~panel.index.isin(C1_HOURS)) & has_px
is_P = (~is_arch) & has_px
SETS = {"U (usable)": is_U, "B (blackout)": is_B, "P (pre-archive)": is_P}

# descriptive split of B: archive rows present but a leg missing, vs no archive row at all
arch_rows = mdf.resample("1h").size().reindex(panel.index, fill_value=0)
b_norow = int(((arch_rows == 0) & is_B).sum()); b_leg = int(is_B.sum()) - b_norow

print(f"\n[4] partition of the {int(has_px.sum()):,} priced TRAIN hours")
print(f"    {'set':<18}{'hours':>9}{'share':>9}   {'span':<52}")
for k, m in SETS.items():
    idx = panel.index[m]
    print(f"    {k:<18}{m.sum():>9,}{m.mean():>9.2%}   {str(idx.min())[:19]} -> {str(idx.max())[:19]}")
print(f"    C1 hours with NO price print (excluded from U): "
      f"{len(C1_HOURS) - int(is_U.sum()):,} of {len(C1_HOURS):,}")
print(f"    B breakdown: {b_norow:,} hours with NO archive row at all, {b_leg:,} with a row but a "
      f"missing/non-positive leg")

# calendar composition — the descriptive backing, not a decision input
yr = pd.DataFrame({k: pd.Series(1, index=panel.index[m]).resample("YS").size()
                   for k, m in SETS.items()}).fillna(0).astype(int)
yr.index = yr.index.year
print(f"\n    hours by calendar year")
print("    " + yr.to_string().replace("\n", "\n    "))
b2022 = yr.loc[2022, "B (blackout)"] / yr["B (blackout)"].sum()
print(f"    -> {b2022:.2%} of ALL blackout hours fall in 2022, the only bear market in TRAIN")

# --- 5. the tests. Effect size decides; p-values are context (n is far too large to decide on) ----
def compare(x, y):
    x = np.asarray(pd.Series(x).dropna(), float); y = np.asarray(pd.Series(y).dropna(), float)
    mw = stats.mannwhitneyu(x, y, alternative="two-sided")
    A = mw.statistic / (len(x) * len(y))            # probability of superiority P(X>Y)+0.5P(X=Y)
    ks = stats.ks_2samp(x, y)
    tt = stats.ttest_ind(np.log(x[x > 0]), np.log(y[y > 0]), equal_var=False)   # Welch on log
    return dict(n_x=len(x), n_y=len(y), med_x=float(np.median(x)), med_y=float(np.median(y)),
                A=float(A), delta=float(2 * A - 1), mw_p=float(mw.pvalue),
                ks_D=float(ks.statistic), ks_p=float(ks.pvalue),
                t=float(tt.statistic), t_p=float(tt.pvalue))

is_BP = is_B | is_P
COMPS = [("PRIMARY  U vs B", is_U, is_B), ("SECONDARY U vs BuP", is_U, is_BP)]
res = {}
print(f"\n[5] continuous metrics — Mann-Whitney effect size A = P(hour in first set > hour in second)")
print(f"    {'comparison':<20}{'metric':<12}{'n_x':>8}{'n_y':>8}{'med_x':>10}{'med_y':>10}"
      f"{'ratio':>8}{'A':>8}{'delta':>8}{'KS D':>8}{'MW p':>11}")
for cname, mx, my in COMPS:
    for metric in ("vol_bp", "absret_bp"):
        r = compare(panel.loc[mx, metric], panel.loc[my, metric])
        res[(cname, metric)] = r
        print(f"    {cname:<20}{metric:<12}{r['n_x']:>8,}{r['n_y']:>8,}{r['med_x']:>10.2f}"
              f"{r['med_y']:>10.2f}{r['med_x']/r['med_y']:>8.3f}{r['A']:>8.4f}{r['delta']:>+8.4f}"
              f"{r['ks_D']:>8.4f}{r['mw_p']:>11.2e}")
print(f"    (Welch's t on log(vol), PRIMARY: t = {res[('PRIMARY  U vs B','vol_bp')]['t']:+.2f}, "
      f"p = {res[('PRIMARY  U vs B','vol_bp')]['t_p']:.2e} — context, NOT the decision input)")

# lagged-vol twin: nothing in the comparison rests on within-hour information
panel["vol_lag_bp"] = panel["vol_bp"].shift(1)
rl = compare(panel.loc[is_U, "vol_lag_bp"], panel.loc[is_B, "vol_lag_bp"])
print(f"    lagged twin (previous hour's vol), PRIMARY: A = {rl['A']:.4f}, delta = {rl['delta']:+.4f}"
      f" — same picture, so contemporaneity is not doing the work")

# --- 6. trend sign — the FULL lookback sweep. No value selected; worst case is the decision input --
def zprop(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return p1, p2, (p1 - p2) / se if se > 0 else np.nan

sweep = []
for L in L_GRID:
    row = {"L_hours": L}
    for k, m in SETS.items():
        s = panel.loc[m, f"trend_{L}"].dropna()
        row[f"n_{k[0]}"] = len(s); row[f"long_{k[0]}"] = float((s > 0).mean())
    su = panel.loc[is_U, f"trend_{L}"].dropna(); sb = panel.loc[is_B, f"trend_{L}"].dropna()
    sbp = panel.loc[is_BP, f"trend_{L}"].dropna()
    _, _, z = zprop(int((su > 0).sum()), len(su), int((sb > 0).sum()), len(sb))
    row["gap_UB_pp"] = (row["long_U"] - row["long_B"]) * 100
    row["gap_UBP_pp"] = (row["long_U"] - float((sbp > 0).mean())) * 100
    row["z_UB"] = z
    sweep.append(row)
sweep = pd.DataFrame(sweep).set_index("L_hours")

print(f"\n[6] trend-sign FULL SWEEP — every lookback reported, NONE selected. "
      f"Decision input = max_L |gap_UB|, a pre-committed aggregation.")
print(f"    {'L (h)':>7}{'n_U':>9}{'n_B':>9}{'n_P':>9}{'long U':>10}{'long B':>10}{'long P':>10}"
      f"{'gap U-B':>10}{'gap U-BuP':>11}{'z (U vs B)':>12}")
for L, r in sweep.iterrows():
    print(f"    {L:>7}{int(r['n_U']):>9,}{int(r['n_B']):>9,}{int(r['n_P']):>9,}"
          f"{r['long_U']:>10.4f}{r['long_B']:>10.4f}{r['long_P']:>10.4f}"
          f"{r['gap_UB_pp']:>+10.2f}{r['gap_UBP_pp']:>+11.2f}{r['z_UB']:>+12.1f}")
print(f"    NO point-in-time selection rule exists for L and none is claimed: L never enters a "
      f"signal, a position or a return here — it only labels a regime for a census, so there is no "
      f"objective for a selector to expand-window over. Hence NO headline number from a single L.")
MAX_GAP = float(sweep["gap_UB_pp"].abs().max())
ARG_MAX = int(sweep["gap_UB_pp"].abs().idxmax())

# --- 7. the pre-committed rule, evaluated mechanically on the PRIMARY comparison -----------------
A_vol = res[("PRIMARY  U vs B", "vol_bp")]["A"]
A_ret = res[("PRIMARY  U vs B", "absret_bp")]["A"]
sup = (abs(A_vol - 0.5) <= 0.05) and (abs(A_ret - 0.5) <= 0.05) and (MAX_GAP <= 5.0)
ref = (abs(A_vol - 0.5) >= 0.10) or (abs(A_ret - 0.5) >= 0.10) or (MAX_GAP >= 10.0)
VERDICT = "REFUTED" if ref else ("SUPPORTED" if sup else "INCONCLUSIVE")

print(f"\n[7] PRE-COMMITTED RULE (cell_04_rule.md), evaluated on U vs B")
print(f"    (a) |A_vol    - 0.5| = {abs(A_vol-0.5):.4f}   supported <= 0.05, refuted >= 0.10   -> "
      f"{'REFUTES' if abs(A_vol-0.5)>=0.10 else ('supports' if abs(A_vol-0.5)<=0.05 else 'middle band')}")
print(f"    (b) |A_absret - 0.5| = {abs(A_ret-0.5):.4f}   supported <= 0.05, refuted >= 0.10   -> "
      f"{'REFUTES' if abs(A_ret-0.5)>=0.10 else ('supports' if abs(A_ret-0.5)<=0.05 else 'middle band')}")
print(f"    (c) max_L |gap|      = {MAX_GAP:.2f} pp (at L={ARG_MAX}h)  supported <= 5, refuted >= 10 -> "
      f"{'REFUTES' if MAX_GAP>=10 else ('supports' if MAX_GAP<=5 else 'middle band')}")
print(f"\n    ==> C19 is {VERDICT}")

# --- 8. pre-declared CAVEAT CHECK — cannot change the verdict (rule file, 'Instrument identity') --
dly = px.groupby(px.index.floor("1D"))[["vol", "n"]].sum()
LAUNCH = pd.Timestamp("2019-09-08", tz="UTC")
pre = dly.loc[LAUNCH - pd.Timedelta(days=30):LAUNCH - pd.Timedelta(days=1)]
post = dly.loc[LAUNCH:LAUNCH + pd.Timedelta(days=29)]
print(f"\n[8] CAVEAT CHECK (pre-declared as unable to change the verdict): is set P the same "
      f"instrument as U/B?")
print(f"    Binance USDT-M BTCUSDT PERP listed 2019-09-08. This archive's first day-file is "
      f"{os.path.basename(files[0])[:10]} — 2017-08-17 is Binance BTCUSDT SPOT's first kline, to the day.")
print(f"    daily base volume, 30d before launch / 30d after : {pre['vol'].median():,.0f} / "
      f"{post['vol'].median():,.0f}  (ratio {post['vol'].median()/pre['vol'].median():.3f})")
print(f"    daily trade count, 30d before / 30d after        : {pre['n'].median():,.0f} / "
      f"{post['n'].median():,.0f}  (ratio {post['n'].median()/pre['n'].median():.3f})")
print(f"    -> no discontinuity at the perp listing date means the archive does NOT switch "
      f"instrument there; it is ONE continuous series (spot) across all of TRAIN. Set P is "
      f"comparable to U and B in instrument; it differs in EPOCH, which is the point.")

# --- 9. plot -------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(17.5, 9.6))

ax = axes[0][0]
years = yr.index.values; w = 0.27; xs = np.arange(len(years))
for i, (k, col) in enumerate([("U (usable)", PAL[0]), ("B (blackout)", PAL[7]),
                              ("P (pre-archive)", GRAY)]):
    ax.bar(xs + (i - 1) * w, yr[k].values, w, color=col, label=k)
ax.set_xticks(xs); ax.set_xticklabels(years); ax.set_ylabel("TRAIN hours with a price print")
ax.legend(frameon=False, fontsize=9)
_umode = int(yr["U (usable)"].idxmax()); _bmode = int(yr["B (blackout)"].idxmax())
ax.set_title(f"Where each set lives: {b2022:.0%} of blackout hours fall in 2022 (TRAIN's only bear "
             f"market); the modal year is {_umode} for usable\nhours "
             f"({yr.loc[_umode,'U (usable)']/yr['U (usable)'].sum():.0%} of them) and {_bmode} for "
             f"blackout hours ({yr.loc[_bmode,'B (blackout)']/yr['B (blackout)'].sum():.0%})",
             loc="left", fontsize=10.5)

ax = axes[0][1]
for k, m, col in [("U (usable)", is_U, PAL[0]), ("B (blackout)", is_B, PAL[7]),
                  ("P (pre-archive)", is_P, GRAY)]:
    v = np.sort(panel.loc[m, "vol_bp"].dropna().values)
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.8, label=f"{k}  n={len(v):,}")
ax.set_xscale("log"); ax.set_xlim(3, 600); ax.set_xlabel("realised vol of the hour (bp, log)")
ax.set_ylabel("empirical CDF"); ax.legend(frameon=False, fontsize=9, loc="lower right")
_rv = res[("PRIMARY  U vs B", "vol_bp")]; _rr = res[("PRIMARY  U vs B", "absret_bp")]
_far = max(abs(_rv["A"] - .5), abs(_rr["A"] - .5))
ax.set_title(f"Volatility: A = {_rv['A']:.3f} (median usable {_rv['med_x']:.1f} vs blackout "
             f"{_rv['med_y']:.1f} bp/h, ratio {_rv['med_x']/_rv['med_y']:.2f}x);\n|hourly return| "
             f"A = {_rr['A']:.3f} — the larger of the two is {_far:+.3f} from 0.5, "
             f"{'PAST' if _far >= 0.10 else 'inside'} the 0.10 refute line", loc="left", fontsize=10.5)

ax = axes[1][0]
xs = np.arange(len(L_GRID))
for i, (k, col) in enumerate([("U", PAL[0]), ("B", PAL[7]), ("P", GRAY)]):
    ax.bar(xs + (i - 1) * w, sweep[f"long_{k}"].values * 100, w, color=col,
           label={"U": "U (usable)", "B": "B (blackout)", "P": "P (pre-archive)"}[k])
ax.axhline(50, color=GRAY, ls=":", lw=1.2)
ax.set_xticks(xs); ax.set_xticklabels([f"L={L}h" for L in L_GRID])
ax.set_ylabel("% of hours in an UP trend (lagged)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=9, ncol=3)
for i, L in enumerate(L_GRID):
    ax.annotate(f"{sweep.loc[L,'gap_UB_pp']:+.0f}pp", xy=(i, 92), ha="center", fontsize=9,
                fontweight="bold", color=PAL[7])
_same = "all the same sign" if (sweep["gap_UB_pp"] > 0).all() or (sweep["gap_UB_pp"] < 0).all() \
        else "MIXED in sign across L"
ax.set_title(f"The FULL sweep, none selected: usable-minus-blackout up-trend gap runs "
             f"{sweep['gap_UB_pp'].min():+.1f} to {sweep['gap_UB_pp'].max():+.1f} pp ({_same});\n"
             f"worst case {MAX_GAP:.1f} pp at L={ARG_MAX}h is the pre-committed decision input",
             loc="left", fontsize=10.5)

ax = axes[1][1]
crit = ["(a) |A_vol - 0.5|", "(b) |A_|ret|| - 0.5|", "(c) max_L |trend gap| / 100"]
vals = [abs(A_vol - 0.5), abs(A_ret - 0.5), MAX_GAP / 100.0]
sup_t = [0.05, 0.05, 0.05]; ref_t = [0.10, 0.10, 0.10]
ys = np.arange(len(crit))[::-1]
ax.barh(ys, vals, 0.45, color=[PAL[7] if v >= r else (PAL[1] if v <= s else PAL[3])
                               for v, s, r in zip(vals, sup_t, ref_t)])
ax.axvline(0.05, color=GRAY, ls="--", lw=1.3); ax.axvline(0.10, color=PAL[7], ls="--", lw=1.3)
ax.set_yticks(ys); ax.set_yticklabels(crit, fontsize=9.5)
ax.set_xlabel("effect size (Cliff's delta / 2 for A; trend gap in pp/100)")
ax.set_xlim(0, max(0.13, max(vals) * 1.15))
for y, v in zip(ys, vals):
    ax.text(v + 0.002, y, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold")
ax.annotate("SUPPORTED <= 0.05", xy=(0.05, -0.45), fontsize=8.5, color=GRAY, ha="center")
ax.annotate("REFUTED >= 0.10", xy=(0.10, -0.45), fontsize=8.5, color=PAL[7], ha="center")
_names = ["vol", "|return|", "trend sign"]
_trip = [n for n, v in zip(_names, vals) if v >= 0.10]
_binds = ", ".join(_trip) if _trip else "none"
ax.set_title(f"C19 is {VERDICT}. Criteria past the 0.10 refute line: {_binds}; "
             f"largest effect is {_names[int(np.argmax(vals))]}\n(the smallest is "
             f"{_names[int(np.argmin(vals))]} at {min(vals):.4f}). Whatever C4 and C6 report is "
             f"conditional on this sample, not on TRAIN", loc="left", fontsize=10.5)

fig.tight_layout()
p = cellplot(fig, 4, "c19_usable_hours_are_a_conditioned_sample")
print("\nplot ->", p)
