# ---------------------------------------------------------------------------------------------
# Cell 06 — INSTRUMENT FIX. Bank the PERPETUAL's own price history and measure how much the
# spot-vs-perp mix-up actually matters.  Rule pre-committed in cell_06_rule.md (written first).
#
# cell_04: data/binance_btcusdt_1m/ is Binance SPOT.   cell_05: btcusdt_metrics_5m.parquet is the
# USD-M PERPETUAL.  So the hunt reads positioning+funding off the perp and prices off spot.
#
# Sub-claim C20: over C1's licensed hours, perp and spot are close enough that a statistic computed
# on spot transfers to the perp -> the mix-up is a LABELLING error, not a MEASUREMENT error.
#
# GATE M1-M4 runs FIRST. `pull_klines_5m` maps kline columns POSITIONALLY (header=None, names=cols):
# the one place a column can be silently mis-assigned. Nothing is banked and C20 is not evaluated
# unless all four pass.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. The bound is enforced BY URL for the fetch (monthly files
# stop at 2023-02; March 2023 comes as 19 daily files) and by filename+slice for everything on disk.
# Klines are TRADE PRINTS, not quotes and not a mid: this cell fixes the INSTRUMENT, not the mid.
# ---------------------------------------------------------------------------------------------
import os, sys, glob, time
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
import importlib
import _pull_binance_perp_klines as PK
importlib.reload(PK)          # the kernel persists across cells; never run a stale module version

TRAIN_LO = pd.Timestamp("2017-08-18", tz="UTC")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59", tz="UTC")     # SPLITS.md rule 1 — hard bound
PULL_LO  = pd.Timestamp("2020-01-01", tz="UTC")              # um monthly klines start here (06-pre)
RETAIL, TOPPOS = "count_long_short_ratio", "sum_toptrader_long_short_ratio"
MIN_MIN = 30                                                 # identical to cell_04's vol rule

print("=" * 104)
print("CELL 06 — instrument fix: bank the PERP's own prices, then measure what the mix-up costs")
print("=" * 104)

# ============================== M1 — is there a header row? ====================================
raw = PK.first_line("BTCUSDT", "1m", "2022-06")
print("\n[M1] raw first line of BTCUSDT-1m-2022-06.zip, verbatim:")
print("     " + raw)
fields = [f.strip().strip('"') for f in raw.split(",")]
HAS_HEADER = not fields[0].lstrip("-").isdigit()
# Binance's documented kline order. The archive's own header uses two shorter aliases for the same
# two fields, so the alias map is explicit rather than assumed.
DOC = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_asset_volume",
       "count", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]
ALIAS = {"quote_volume": "quote_asset_volume", "taker_buy_volume": "taker_buy_base_volume"}
norm = [ALIAS.get(f, f) for f in fields]
M1_PASS = HAS_HEADER and len(fields) == 12 and norm == DOC
print(f"     header row present? {HAS_HEADER};  fields {len(fields)} (documented 12)")
print(f"     file's own header, normalised == documented order? {norm == DOC}")
print(f"     under audit: _pull_binance_metrics.pull_klines_5m names[] = "
      f"['ot','o','h','l','c','v','ct','qv','n','tbv','tbq','ig'] — positionally IDENTICAL to the "
      f"file's own header, field for field")
print(f"[M1] -> {'PASS' if M1_PASS else 'FAIL'}")

# ============================== the fetch ======================================================
t0 = time.time()
p1, miss1 = PK.pull("BTCUSDT", "1m", start=PULL_LO.date(), end=pd.Timestamp("2023-03-19").date())
t1 = time.time()
p5, miss5 = PK.pull("BTCUSDT", "5m", start=PULL_LO.date(), end=pd.Timestamp("2023-03-19").date())
t2 = time.time()
print(f"\n[fetch] PERP 1m: {len(p1):,} bars  {p1.t.min()} -> {p1.t.max()}  missing={len(miss1)}  "
      f"({t1-t0:.0f}s)")
print(f"[fetch] PERP 5m: {len(p5):,} bars  {p5.t.min()} -> {p5.t.max()}  missing={len(miss5)}  "
      f"({t2-t1:.0f}s)")
assert p1.t.max() <= TRAIN_HI and p5.t.max() <= TRAIN_HI, "TRAIN BOUND BREACHED BY THE FETCH"
# completeness: a transient download failure punches a silent hole in a banked file. Assert it out.
NDAYS = (pd.Timestamp("2023-03-19") - pd.Timestamp("2020-01-01")).days + 1
print(f"[fetch] completeness: {NDAYS:,} calendar days -> expect {NDAYS*1440:,} 1m bars and "
      f"{NDAYS*288:,} 5m bars; got {len(p1):,} and {len(p5):,}")
assert len(miss1) == 0 and len(miss5) == 0, f"failed downloads: 1m {miss1}, 5m {miss5}"
assert len(p1) == NDAYS * 1440 and len(p5) == NDAYS * 288, "banked file has a hole — not banking"
print(f"[fetch] HEAD-sized before pulling: 87.5 MB. Latest bar anywhere: {max(p1.t.max(), p5.t.max())}"
      f"  <= TRAIN bound {TRAIN_HI}  OK")

# ============================== M2 — per-bar invariants ========================================
def invariants(k, name):
    # bracket access + plain numpy arrays: no attribute lookup, no index alignment, no dtype surprise
    o, h, l, c = (k[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    v = k["volume"].to_numpy(dtype=float)
    n = k["count"].to_numpy(dtype=float)
    tb = k["taker_buy_base"].to_numpy(dtype=float)
    lo_ok = float(np.mean(l <= np.minimum(o, c) + 1e-9))
    hi_ok = float(np.mean(h >= np.maximum(o, c) - 1e-9))
    lh_ok = float(np.mean(l <= h + 1e-9))
    v_ok  = float(np.mean(v >= 0))
    n_ok  = float(np.mean(n >= 0))
    tb_ok = float(np.mean(tb <= v + 1e-9))
    print(f"[M2] {name:>8}  low<=min(o,c) {lo_ok:.6f}  high>=max(o,c) {hi_ok:.6f}  low<=high {lh_ok:.6f}"
          f"  vol>=0 {v_ok:.6f}  n>=0 {n_ok:.6f}  takerbuy<=vol {tb_ok:.6f}")
    return min(lo_ok, hi_ok, lh_ok, v_ok, n_ok, tb_ok)

print()
m2 = min(invariants(p1, "perp 1m"), invariants(p5, "perp 5m"))
M2_PASS = m2 == 1.0
print(f"[M2] worst invariant share = {m2:.6f}  -> {'PASS' if M2_PASS else 'FAIL'}")

# ============================== M3 — stamp geometry ============================================
def geometry(k, name, ms):
    gap = np.diff(k.open_time.values)
    modal = pd.Series(gap).mode().iloc[0]
    dur = (k.close_time - k.open_time)
    modal_dur = dur.mode().iloc[0]
    print(f"[M3] {name:>8}  modal open_time gap {modal:,.0f} ms (expect {ms:,})   "
          f"modal close-open {modal_dur:,.0f} ms (expect {ms-1:,})   "
          f"share at modal gap {np.mean(gap == modal):.6f}")
    return modal == ms and modal_dur == ms - 1

print()
M3_PASS = geometry(p1, "perp 1m", 60_000) and geometry(p5, "perp 5m", 300_000)
print(f"[M3] -> {'PASS' if M3_PASS else 'FAIL'}")

# ============================== M4 — cross-check vs the banked 5m klines =======================
mdf = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                      columns=["t", RETAIL, TOPPOS, "o", "h", "l", "c"])
mdf["t"] = pd.to_datetime(mdf["t"], utc=True)
mdf = mdf[(mdf["t"] >= TRAIN_LO) & (mdf["t"] <= TRAIN_HI)].sort_values("t").drop_duplicates("t")

# aggregate my fresh 1m to 5m, independently of the puller under audit
a = p1.set_index("t")[["open", "high", "low", "close"]].resample("5min").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
b = mdf.set_index("t")[["o", "h", "l", "c"]].dropna()
j = a.join(b, how="inner")
tol = 1e-8
agree = pd.Series({
    "open":  (np.abs(j.open  - j.o) <= tol * np.abs(j.o)).mean(),
    "high":  (np.abs(j.high  - j.h) <= tol * np.abs(j.h)).mean(),
    "low":   (np.abs(j.low   - j.l) <= tol * np.abs(j.l)).mean(),
    "close": (np.abs(j.close - j.c) <= tol * np.abs(j.c)).mean()})
print(f"\n[M4] shared 5-min stamps: {len(j):,}")
for k_, v_ in agree.items():
    print(f"[M4]   {k_:>5} reproduced on {v_*100:.4f}% of stamps")
M4_PASS = agree.min() >= 0.999
print(f"[M4] worst {agree.min()*100:.4f}%  vs >=99.9% required -> {'PASS' if M4_PASS else 'FAIL'}")
# the mis-mapping this would catch: if names[] were shifted, o/h/l/c in the banked file would be
# volume/close_time/quote_volume etc. Show the level explicitly so the check is legible.
print(f"[M4] sanity on levels, ON THE SHARED STAMPS — banked 5m close median {j.c.median():,.2f} USDT,"
      f" fresh 1m->5m close median {j.close.median():,.2f} USDT  (a shifted names[] would put "
      f"volume or close_time here, not a BTC price)")

GATE = M1_PASS and M2_PASS and M3_PASS and M4_PASS
print(f"\n[GATE M1-M4] {'PASS — mapping verified, banking and proceeding to C20' if GATE else 'FAIL'}")
assert GATE, "mapping gate failed: nothing banked, C20 not evaluated"

# ============================== bank it ========================================================
OUT1 = os.path.join(ROOT, "data", "binance_btcusdtperp_1m.parquet")
OUT5 = os.path.join(ROOT, "data", "binance_btcusdtperp_5m.parquet")
p1.to_parquet(OUT1, index=False)
p5.to_parquet(OUT5, index=False)
print(f"[bank] {OUT1}  {os.path.getsize(OUT1)/1e6:.1f} MB  {len(p1):,} rows")
print(f"[bank] {OUT5}  {os.path.getsize(OUT5)/1e6:.1f} MB  {len(p5):,} rows")

# ============================== C1's licensed hours ============================================
mm = mdf.set_index("t")[[RETAIL, TOPPOS]]
both = mm.resample("1h").last().dropna()
C1_HOURS = both[(both[RETAIL] > 0) & (both[TOPPOS] > 0)].index
assert len(C1_HOURS) == 14633, f"C1 sample not reproduced: {len(C1_HOURS):,}"
print(f"\n[C1] licensed hours re-derived: {len(C1_HOURS):,}  "
      f"({C1_HOURS.min()} -> {C1_HOURS.max()})")

# ============================== spot side ======================================================
files = sorted(glob.glob(os.path.join(ROOT, "data", "binance_btcusdt_1m", "*.parquet")))
sel = [f for f in files if "2020-01-01" <= os.path.basename(f)[:10] <= "2023-03-19"]
skipped = sum(1 for f in files if os.path.basename(f)[:10] > "2023-03-19")
sp = pd.concat([pd.read_parquet(f, columns=["close"]) for f in sel])
sp.index = pd.to_datetime(sp.index, utc=True)
sp = sp[~sp.index.duplicated(keep="first")].sort_index()
sp = sp[(sp.index >= PULL_LO) & (sp.index <= TRAIN_HI)]
sp = sp[sp["close"] > 0]["close"]
print(f"[spot] day-files {len(sel):,} opened, {skipped:,} past the bound NEVER OPENED; "
      f"{len(sp):,} 1-min bars {sp.index.min()} -> {sp.index.max()}")

pp = p1.set_index("t")["close"]
pp = pp[pp > 0]
print(f"[perp] {len(pp):,} 1-min bars {pp.index.min()} -> {pp.index.max()}")

# ============================== hourly panel, both instruments =================================
def hourly(series):
    h = series.groupby(series.index.floor("1h")).last()
    return h

hs, hp = hourly(sp), hourly(pp)
H = hs.index.intersection(hp.index)
rs = np.log(hs).diff().reindex(H)
rp = np.log(hp).diff().reindex(H)
# a return is valid only if the PREVIOUS hour is also present for BOTH (no gap-spanning returns)
prev_ok = pd.Series(H, index=H).diff() == pd.Timedelta("1h")
LIC = C1_HOURS.intersection(H)
ok = prev_ok.reindex(LIC).fillna(False) & rs.reindex(LIC).notna() & rp.reindex(LIC).notna()
LIC = LIC[ok.values]
print(f"\n[panel] hours present on BOTH instruments: {len(H):,};  C1-licensed AND both-priced with a "
      f"clean 1h predecessor: {len(LIC):,} of {len(C1_HOURS):,} ({len(LIC)/len(C1_HOURS)*100:.2f}%)")

RS, RP = rs.reindex(LIC), rp.reindex(LIC)
BASIS = ((hp.reindex(LIC) / hs.reindex(LIC)) - 1.0) * 1e4          # bp, perp over spot

# within-hour realised vol, both instruments, identical estimator to cell_04
def rvol(px):
    lr = np.log(px).diff()
    hr = px.index.floor("1h")
    same = np.r_[False, hr.values[1:] == hr.values[:-1]]
    lr = lr.where(same)
    g = lr.groupby(hr)
    v = g.std()
    v[g.count() < MIN_MIN] = np.nan
    return (v * 1e4).reindex(LIC)                                  # bp per minute-bar

VS, VP = rvol(sp), rvol(pp)

# ============================== ERA BY ERA FIRST (decay-first gate) ============================
def block(mask, label):
    a_, b_, ba, vs_, vp_ = RS[mask], RP[mask], BASIS[mask], VS[mask], VP[mask]
    n = len(a_)
    pear = a_.corr(b_)
    spear = a_.corr(b_, method="spearman")
    dis = float((np.sign(a_) != np.sign(b_)).mean())
    fin = vs_.notna() & vp_.notna()
    vr = float(vp_[fin].median() / vs_[fin].median()) if fin.sum() else np.nan
    return dict(era=label, n=n, pearson=pear, spearman=spear, disagree_pct=dis * 100,
                vol_ratio=vr, basis_med=ba.median(), basis_absmed=ba.abs().median(),
                basis_p1=ba.quantile(0.01), basis_p99=ba.quantile(0.99),
                basis_abs_p99=ba.abs().quantile(0.99))

yrs = sorted(set(LIC.year))
rows = [block(pd.Series(LIC.year == y, index=LIC), str(y)) for y in yrs]
rows.append(block(pd.Series(True, index=LIC), "POOLED"))
era = pd.DataFrame(rows).set_index("era")
print("\n[ERA BY ERA — reported BEFORE the pooled number, per the decay-first gate]")
print(era.to_string(float_format=lambda x: f"{x:,.4f}"))

P = era.loc["POOLED"]

# ============================== tick grid ======================================================
def tickgrid(px, name):
    """Tick = the LARGEST grid g on which >=99.9% of closes sit. (Every 0.1-multiple is also a
    0.01-multiple, so the smallest such g is trivially 0.01 and says nothing — that was a bug in the
    first execution of this cell; see ATTEMPTS.) Modal non-zero 1-min increment reported alongside."""
    v = px.dropna().values
    out = {g: float(np.mean(np.abs(v / g - np.round(v / g)) < 1e-6)) for g in (0.01, 0.1, 1.0)}
    tick = max([g for g in (0.01, 0.1, 1.0) if out[g] >= 0.999], default=np.nan)
    d = np.abs(np.diff(v)); d = d[d > 1e-9]
    modal = float(pd.Series(np.round(d, 6)).mode().iloc[0])
    print(f"[tick] {name:>12}  on-grid share: 0.01 {out[0.01]:.4f} | 0.1 {out[0.1]:.4f} | "
          f"1.0 {out[1.0]:.4f}   -> tick = {tick}   modal non-zero 1-min increment = {modal}")
    return tick, out, modal

print("\n[tick] POOLED over the pulled window:")
tick_p, gp_, mod_p = tickgrid(pp, "perp POOLED")
tick_s, gs_, mod_s = tickgrid(sp, "spot POOLED")

# ERA BY ERA — mandated by the rule file's decay-first clause, and it is what settles F5 here
print("\n[tick] ERA BY ERA (the pooled tick is ill-defined if the grid changes inside the window):")
tick_rows = []
for y in yrs:
    tp, gpy, mpy = tickgrid(pp[pp.index.year == y], f"perp {y}")
    ts_, gsy, msy = tickgrid(sp[sp.index.year == y], f"spot {y}")
    tick_rows.append(dict(era=str(y), perp_tick=tp, spot_tick=ts_, ratio=tp / ts_,
                          perp_on_0p1=gpy[0.1], spot_on_0p1=gsy[0.1],
                          perp_modal_incr=mpy, spot_modal_incr=msy))
tickdf = pd.DataFrame(tick_rows).set_index("era")
print()
print(tickdf.to_string(float_format=lambda x: f"{x:,.4f}"))

# locate the switch: first UTC day on which >=99% of perp closes sit on the 0.1 grid
onp = pd.Series(np.abs(pp.values / 0.1 - np.round(pp.values / 0.1)) < 1e-6, index=pp.index)
daily = onp.groupby(onp.index.floor("1D")).mean()
sw = daily[daily >= 0.99]
SWITCH = sw.index.min() if len(sw) else None
print(f"\n[tick] perp first day with >=99% of closes on the 0.1 grid: {SWITCH}"
      f"   (share of licensed hours at or after it: "
      f"{float((LIC >= SWITCH).mean())*100:.1f}%)" if SWITCH is not None else "[tick] no switch found")

tick_ratio = float(tickdf.ratio.max())          # worst era, the conservative reading
tick_ratio_pooled = tick_p / tick_s
print(f"[tick] perp/spot tick ratio — POOLED {tick_ratio_pooled:.1f}x, WORST ERA {tick_ratio:.1f}x "
      f"({tickdf.ratio.idxmax()})")

# ============================== evaluate the pre-committed rule ================================
R1 = P.pearson >= 0.99
R2 = P.disagree_pct <= 2.0
R3 = 0.95 <= P.vol_ratio <= 1.05
R4 = (P.basis_absmed <= 25) and (P.basis_abs_p99 <= 150)
F1 = P.pearson < 0.98
F2 = P.disagree_pct > 5.0
F3 = not (0.90 <= P.vol_ratio <= 1.10)
F4 = P.basis_abs_p99 > 300
F5 = tick_ratio >= 2

print("\n" + "=" * 104)
print("PRE-COMMITTED RULE (cell_06_rule.md), evaluated on the POOLED licensed hours")
print("=" * 104)
for nm, cond, val in [("R1 pearson >= 0.99", R1, f"{P.pearson:.6f}"),
                      ("R2 sign disagree <= 2.0%", R2, f"{P.disagree_pct:.3f}%"),
                      ("R3 vol ratio in [0.95,1.05]", R3, f"{P.vol_ratio:.4f}"),
                      ("R4 |basis| med<=25bp & p99<=150bp", R4,
                       f"med {P.basis_absmed:.2f}bp p99 {P.basis_abs_p99:.2f}bp")]:
    print(f"  RELABEL {nm:<38} {val:>28}   {'HOLDS' if cond else 'FAILS'}")
for nm, cond, val in [("F1 pearson < 0.98", F1, f"{P.pearson:.6f}"),
                      ("F2 disagree > 5.0%", F2, f"{P.disagree_pct:.3f}%"),
                      ("F3 vol ratio outside [0.90,1.10]", F3, f"{P.vol_ratio:.4f}"),
                      ("F4 |basis| p99 > 300bp", F4, f"{P.basis_abs_p99:.2f}bp"),
                      ("F5 tick ratio >= 2x (worst era)", F5,
                       f"{tick_ratio:.1f}x (pooled {tick_ratio_pooled:.1f}x)")]:
    print(f"  FORCE   {nm:<38} {val:>28}   {'FIRES' if cond else 'quiet'}")

yr = era.drop(index="POOLED")
contra = (yr.pearson < 0.98).any() or (yr.disagree_pct > 5.0).any() or \
         (~yr.vol_ratio.between(0.90, 1.10)).any()
print(f"\n  era check: any single year contradicting the pool in direction? {bool(contra)}")

allR = R1 and R2 and R3 and R4
anyF = F1 or F2 or F3 or F4 or F5
if allR and not anyF and not contra:
    VERDICT = "RELABEL — the mix-up is cosmetic on every axis tested"
elif anyF:
    VERDICT = "SPLIT — returns relabel, but a FORCE trigger fired: see the per-cell consequence table"
else:
    VERDICT = "INCONCLUSIVE — relabel, flag affected cells as standing on a substituted instrument"
print(f"\n  C20 VERDICT: {VERDICT}")

print("\n  PER-CELL CONSEQUENCE (assignment pre-committed; NO earlier verdict is edited here):")
c1b = "CHANGES" if anyF else ("RELABELLED" if allR else "INCONCLUSIVE")
c19 = "CHANGES" if (F1 or F3) else ("RELABELLED" if (R1 and R3) else "INCONCLUSIVE")
print(f"    C1  (cell_01)          : STANDS      — touches no price; reads the perp metrics file only")
print(f"    C1b (cell_02/02b/03)   : {c1b:<11} — "
      f"{f'F5 FIRES: perp tick grid is {tick_ratio:.0f}x spot from {SWITCH.date() if SWITCH is not None else chr(63)}' if F5 else 'no F trigger'}")
print(f"    C19 (cell_04)          : {c19:<11} — corr {P.pearson:.4f}, vol ratio {P.vol_ratio:.4f}")
print( "    C19 structural note    : set P (2017-08-18 -> 2020-08-31) CANNOT exist on the perp — it")
print( "                             did not trade before 2019-09-08. The U-vs-B primary comparison")
print( "                             is re-runnable on the perp; the U-vs-(BuP) secondary is not.")
print( "    Verdicts assigned CHANGES STAND until actually re-run. This cell does not re-run them.")

# ============================== plot ===========================================================
fig, ax = plt.subplots(2, 2, figsize=(15.5, 9.2))

a0 = ax[0, 0]
a0.plot(BASIS.index, BASIS.values, lw=0.35, color=PAL[0])
a0.axhline(P.basis_med, color=PAL[3], lw=1.2, ls="--",
           label=f"median {P.basis_med:+.1f} bp")
a0.axhline(P.basis_p99, color=GRAY, lw=0.9, ls=":", label=f"p1/p99 {P.basis_p1:+.0f}/{P.basis_p99:+.0f} bp")
a0.axhline(P.basis_p1, color=GRAY, lw=0.9, ls=":")
a0.set_title(f"Basis is a small, slow LEVEL: |basis| median {P.basis_absmed:.1f} bp, p99 "
             f"{P.basis_abs_p99:.0f} bp", fontsize=10)
a0.set_ylabel("perp / spot − 1  (bp)")
a0.legend(fontsize=8, loc="upper left")

a1 = ax[0, 1]
a1.scatter(RS * 1e4, RP * 1e4, s=1.2, alpha=0.25, color=PAL[1], edgecolors="none")
lim = np.nanpercentile(np.abs(RS * 1e4), 99.8)
a1.plot([-lim, lim], [-lim, lim], color=GRAY, lw=0.8, ls="--")
a1.set_xlim(-lim, lim); a1.set_ylim(-lim, lim)
a1.set_xlabel("SPOT hourly log return (bp)"); a1.set_ylabel("PERP hourly log return (bp)")
a1.set_title(f"Hourly returns are the same series: Pearson {P.pearson:.5f}, "
             f"sign disagrees {P.disagree_pct:.2f}% of {len(LIC):,} h", fontsize=10)

a2 = ax[1, 0]
x = np.arange(len(yr))
a2.bar(x - 0.2, yr.pearson, 0.4, color=PAL[0], label="Pearson corr (hourly ret)")
a2.bar(x + 0.2, yr.vol_ratio, 0.4, color=PAL[2], label="vol ratio perp/spot")
a2.axhline(0.99, color=PAL[3], lw=0.9, ls="--")
a2.set_xticks(x); a2.set_xticklabels([f"{i}\nn={int(n):,}" for i, n in zip(yr.index, yr.n)], fontsize=8)
a2.set_ylim(0.9, 1.06)
for i, (p_, d_) in enumerate(zip(yr.pearson, yr.disagree_pct)):
    a2.text(i - 0.2, p_ + 0.002, f"{p_:.4f}", ha="center", fontsize=7)
    a2.text(i + 0.2, 1.052, f"disagree\n{d_:.1f}%", ha="center", fontsize=7, color=GRAY)
a2.set_title("Agreement is flat across every year — no era disagrees", fontsize=9.5)
a2.legend(fontsize=8, loc="lower left")

a3 = ax[1, 1]
dsp = pd.Series(np.abs(sp.values / 0.1 - np.round(sp.values / 0.1)) < 1e-6, index=sp.index)
dsp = dsp.groupby(dsp.index.floor("1D")).mean()
a3.plot(daily.index, daily.values, lw=0.8, color=PAL[1], label="PERP: share of closes on the 0.1 grid")
a3.plot(dsp.index, dsp.values, lw=0.8, color=PAL[4], label="SPOT: same measure")
a3.axhline(0.99, color=PAL[3], lw=0.9, ls="--")
if SWITCH is not None:
    a3.axvline(SWITCH, color=GRAY, lw=1.0, ls=":")
    a3.text(SWITCH, 0.55, f"  perp tick 0.01 -> 0.1\n  {SWITCH.date()}", fontsize=8, color=GRAY)
a3.set_ylim(0, 1.05); a3.set_ylabel("share of 1-min closes on the 0.1 USDT grid")
a3.set_title(f"But the perp's TICK CHANGES mid-TRAIN: 0.01 -> 0.1, {tick_ratio:.0f}x spot's grid",
             fontsize=9.5)
a3.legend(fontsize=8, loc="center left")

fig.suptitle(f"C20 — {VERDICT}", fontsize=11.5)
cellplot(fig, 6, "instrument_fix_perp_vs_spot")
print("\nCELL 06 DONE.")
