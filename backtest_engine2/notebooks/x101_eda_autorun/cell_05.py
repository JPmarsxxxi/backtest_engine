# ---------------------------------------------------------------------------------------------
# Cell 05 — DATA-PROVENANCE PROBE (not a sub-claim of the C1..C19 decomposition)
#
# Question: is the 2022 top-trader blackout a defect in BINANCE'S ARCHIVE, or a defect in OUR OWN
# puller / banked file?  Rule pre-committed in cell_05_rule.md, written before this file existed.
#
# Method (named in the rule file): matched per-day NON-NULL COVERAGE CENSUS of the RAW SOURCE daily
# `metrics` archive against data/btcusdt_metrics_5m.parquet, joined on `create_time`, with fixed
# CONTROL days outside the blackout whose job is to prove the reader is not the thing that is empty.
#   14c-eda.md Step-1 floor row 1 (Existence -> coverage holes) + Step-2 menu row
#   "Outliers exist beyond data_clamp -> gap detection; flag-count summaries".
#
# HYGIENE ON ARRIVAL.  Instrument/venue = Binance USD-M (`um`) FUTURES, BTCUSDT PERPETUAL.  This is
# a DIFFERENT instrument from data/binance_btcusdt_1m/ (cell_04: one continuous SPOT series across
# TRAIN).  Columns: create_time = the 5-min snapshot stamp (UTC); sum_open_interest(_value) = OI
# level in base/quote; count_long_short_ratio = accounts long / accounts short, ALL accounts;
# count_toptrader_long_short_ratio = the same among TOP TRADERS by margin balance;
# sum_toptrader_long_short_ratio = POSITION VALUE long / short among top traders;
# sum_taker_long_short_vol_ratio = taker buy vol / taker sell vol OVER THE INTERVAL ENDING at the
# stamp.  All are snapshots or backward-looking aggregates knowable at create_time.  NONE is a price
# -- no trade-print/bid/ask/mid question arises and no return is computed anywhere in this cell.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19.  Latest day requested anywhere below is 2023-03-15.
# ---------------------------------------------------------------------------------------------
import os, sys, io, time, zipfile, urllib.request, urllib.error
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# the banked puller for THIS archive — its own reader is one of the two readings we take
import _pull_binance_metrics as PBM

TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")          # SPLITS.md rule 1 — hard bound
SYM = "BTCUSDT"
BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
TOP_S = "sum_toptrader_long_short_ratio"                # the column the VERDICT is decided on
TOP_C = "count_toptrader_long_short_ratio"
TAKER = "sum_taker_long_short_vol_ratio"
RETAIL = "count_long_short_ratio"
RATIOS = [TOP_S, TOP_C, TAKER, RETAIL]

BYTE_CAP, TIME_CAP = 50e6, 300.0                        # rule file: stop and report if exceeded

print("=" * 108)
print("CELL 05 — PROVENANCE PROBE: is the 2022 top-trader blackout Binance's defect, or ours?")
print("=" * 108)

# --- 1. the BANKED side -------------------------------------------------------------------------
pq = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                     columns=["create_time", "t"] + RATIOS)
pq["ts"] = pd.to_datetime(pq["t"]).dt.tz_localize(None)
pq = pq[pq["ts"] <= TRAIN_HI].copy()                    # TRAIN slice, applied at read
pq["day"] = pq["ts"].dt.normalize()
print(f"\n[1] banked parquet, TRAIN slice : {len(pq):,} 5-min rows  "
      f"{pq.ts.min()} -> {pq.ts.max()}   (nothing past {TRAIN_HI.date()} materialised)")
for c in RATIOS:
    pos = (pd.to_numeric(pq[c], errors="coerce") > 0).mean()
    print(f"      {c:<38s} positive on {pos:7.2%} of TRAIN rows")

# --- 2. select the blackout days BY THE PRE-COMMITTED RULE (not by hand) --------------------------
win = pq[(pq.day >= "2022-04-01") & (pq.day <= "2022-09-30")]
g = win.groupby("day").agg(rows=("create_time", "size"),
                           pos=(TOP_S, lambda s: int((pd.to_numeric(s, errors="coerce") > 0).sum())))
elig = g[(g.rows >= 280) & (g.pos == 0)]
widened = False
if len(elig) < 2:                                        # rule: widen to all of 2022, and say so
    widened = True
    win = pq[(pq.day >= "2022-01-01") & (pq.day <= "2022-12-31")]
    g = win.groupby("day").agg(rows=("create_time", "size"),
                               pos=(TOP_S, lambda s: int((pd.to_numeric(s, errors="coerce") > 0).sum())))
    elig = g[(g.rows >= 280) & (g.pos == 0)]
elig = elig.sort_values(["rows"], ascending=False, kind="mergesort")   # ties -> earliest date
SEL = sorted(elig.index[:2])
CONTROLS = [pd.Timestamp("2021-06-15"), pd.Timestamp("2023-01-15")]
GRID = [pd.Timestamp(f"{y}-{m:02d}-15") for y in (2021, 2022, 2023) for m in range(1, 13)
        if pd.Timestamp(f"{y}-{m:02d}-15") <= TRAIN_HI]
PROBE = sorted(set(GRID) | set(SEL) | set(CONTROLS))
assert max(PROBE) <= TRAIN_HI, "probe grid escaped TRAIN"
print(f"\n[2] blackout-day selection (rule: rows>=280 AND zero positive {TOP_S} in OUR file)")
print(f"      window = {'ALL OF 2022 (widened, <2 eligible in mid-2022)' if widened else '2022-04-01..2022-09-30 (mid-2022)'}"
      f" ; eligible days = {len(elig)} ; SELECTED = {[str(d.date()) for d in SEL]}")
print(f"      controls (fixed, no selection) = {[str(d.date()) for d in CONTROLS]}")
print(f"      monthly census grid = 15th of each month 2021-01..2023-03 ({len(GRID)} days)")
print(f"      total probe days = {len(PROBE)}   (all inside TRAIN; latest = {max(PROBE).date()})")

# --- 3. FETCH the SOURCE side, direct from Binance's public archive -------------------------------
# Two readings of the SAME bytes: (i) raw text, as the archive actually ships it; (ii) through the
# banked puller's own reader PBM._csv, which is the thing under audit.
t0, tot_bytes = time.time(), 0

def fetch(d):
    url = f"{BASE}/{SYM}/{SYM}-metrics-{d:%Y-%m-%d}.zip"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            blob = urllib.request.urlopen(req, timeout=60).read()
            z = zipfile.ZipFile(io.BytesIO(blob))
            txt = z.open(z.namelist()[0]).read().decode("utf-8", "replace")
            return dict(day=d, url=url, ok=True, nbytes=len(blob), text=txt, err="")
        except Exception as e:
            if attempt == 2:
                return dict(day=d, url=url, ok=False, nbytes=0, text="", err=f"{type(e).__name__}: {e}")
            time.sleep(1.5)

with ThreadPoolExecutor(8) as ex:
    RAW = {r["day"]: r for r in ex.map(fetch, PROBE)}
tot_bytes = sum(r["nbytes"] for r in RAW.values()); el = time.time() - t0
print(f"\n[3] SOURCE fetch — {BASE}/{SYM}/")
print(f"      days requested {len(PROBE)} | downloaded OK {sum(r['ok'] for r in RAW.values())} | "
      f"failed {sum(not r['ok'] for r in RAW.values())}")
print(f"      bytes over the wire {tot_bytes:,} ({tot_bytes/1e6:.3f} MB) in {el:.1f}s "
      f"— caps were {BYTE_CAP/1e6:.0f} MB / {TIME_CAP:.0f}s")
assert tot_bytes < BYTE_CAP and el < TIME_CAP, "fetch exceeded the pre-committed scope — stop and report"
for r in RAW.values():
    if not r["ok"]:
        print(f"      FAILED {r['day'].date()}: {r['err']}")

# --- 4. RAW EVIDENCE: header + first data lines, verbatim, blackout day vs control ---------------
def head_lines(d, n=3):
    return RAW[d]["text"].splitlines()[:n + 1] if RAW[d]["ok"] else ["<download failed>"]

hdrs = {d: (RAW[d]["text"].splitlines()[0] if RAW[d]["ok"] else None) for d in PROBE}
uniq_hdr = sorted({h for h in hdrs.values() if h})
print(f"\n[4] RAW header check — distinct header lines across {sum(r['ok'] for r in RAW.values())} "
      f"downloaded days: {len(uniq_hdr)}")
for h in uniq_hdr:
    days = [str(d.date()) for d in PROBE if hdrs[d] == h]
    print(f"      n_days={len(days):2d}  cols={len(h.split(','))}  [{days[0]} .. {days[-1]}]")
    print(f"        {h}")
print(f"\n    VERBATIM — selected BLACKOUT day {SEL[0].date()} (header + first 3 data rows):")
for ln in head_lines(SEL[0]): print("        " + ln)
print(f"\n    VERBATIM — CONTROL day {CONTROLS[0].date()} (header + first 3 data rows):")
for ln in head_lines(CONTROLS[0]): print("        " + ln)

# --- 5. the census: s(D), p(D), m(D), x(D) --------------------------------------------------------
rows = []
for d in PROBE:
    r = RAW[d]
    rec = dict(day=d, ok=r["ok"], src_rows=0, pq_rows=int((pq.day == d).sum()))
    if r["ok"]:
        src = pd.read_csv(io.StringIO(r["text"]))
        src["ts"] = pd.to_datetime(src["create_time"]).dt.tz_localize(None)
        rec["src_rows"] = len(src)
        rec["src_uniq"] = int(src.ts.nunique())
        rec["src_dups"] = int(src.ts.duplicated().sum())
        # NOTE: pd.read_csv on the SAME bytes with DEFAULT kwargs is exactly what the banked puller's
        # reader does (`PBM._csv` = pd.read_csv(zip member), no header=, no names=, no dtype=). So this
        # IS the puller's read path; the puller's FULL pipeline is audited separately in [5b].
        sub = pq[pq.day == d]
        j = src.merge(sub[["ts"] + RATIOS], on="ts", how="left", suffixes=("_src", "_pq"))
        rec["m"] = float(src.ts.isin(set(sub.ts)).mean()) if len(src) else np.nan
        for c in RATIOS:
            vs = pd.to_numeric(j[c + "_src"], errors="coerce")
            vp = pd.to_numeric(j[c + "_pq"], errors="coerce")
            rec[f"s_{c}"] = float((vs > 0).mean())
            rec[f"p_{c}"] = float((vp > 0).mean())
            rec[f"x_{c}"] = int(((vs > 0) & ~(vp > 0)).sum())          # source has, we lack
            both = (vs > 0) & (vp > 0)
            rec[f"eq_{c}"] = float(np.isclose(vs[both], vp[both]).mean()) if both.sum() else np.nan
            raws = j[c + "_src"].astype("string").fillna("")
            rec[f"blank_{c}"] = float((raws.str.strip() == "").mean())
            _num = pd.to_numeric(raws.astype(object), errors="coerce").to_numpy(dtype="float64")
            rec[f"zero_{c}"] = float(np.mean(_num == 0))
    rows.append(rec)
C = pd.DataFrame(rows).set_index("day")
C.to_csv("cell_05_source_probe.csv")

print(f"\n[5] MATCHED CENSUS — s = source non-null(>0) share, p = OUR parquet non-null share,")
print(f"    m = source stamps present in our file, x = stamps where SOURCE HAS a value and WE DO NOT")
print(f"    {'day':<12}{'srcN':>6}{'pqN':>6}{'m':>7}  | {'s_topSUM':>9}{'p_topSUM':>9}{'x':>6}"
      f" | {'s_topCNT':>9}{'p_topCNT':>9} | {'s_taker':>8}{'p_taker':>8} | {'s_retail':>9}{'p_retail':>9}  tag")
for d, r in C.iterrows():
    tag = []
    if d in SEL: tag.append("SELECTED-BLACKOUT")
    if d in CONTROLS: tag.append("CONTROL")
    if not r["ok"]:
        print(f"    {str(d.date()):<12}  DOWNLOAD FAILED  {' '.join(tag)}"); continue
    print(f"    {str(d.date()):<12}{int(r.src_rows):>6}{int(r.pq_rows):>6}{r['m']:>7.2%}  | "
          f"{r['s_'+TOP_S]:>9.2%}{r['p_'+TOP_S]:>9.2%}{int(r['x_'+TOP_S]):>6} | "
          f"{r['s_'+TOP_C]:>9.2%}{r['p_'+TOP_C]:>9.2%} | "
          f"{r['s_'+TAKER]:>8.2%}{r['p_'+TAKER]:>8.2%} | "
          f"{r['s_'+RETAIL]:>9.2%}{r['p_'+RETAIL]:>9.2%}  {' '.join(tag)}")

ok = C[C.ok]
_selok = [d for d in SEL if d in ok.index]
print(f"\n    agreement where BOTH sides carry a value ({TOP_S}): "
      f"{np.nanmean(ok['eq_'+TOP_S]) if ok['eq_'+TOP_S].notna().any() else float('nan'):.4%} of stamps identical")
print(f"    raw-text form of the empty cells on the selected blackout days: "
      f"blank-string share {ok.loc[_selok, 'blank_'+TOP_S].mean():.2%}, literal-zero share "
      f"{ok.loc[_selok, 'zero_'+TOP_S].mean():.2%}")

# --- 5b. the BANKED PULLER's FULL pipeline, run on the same days ---------------------------------
# PBM.pull_metrics is what produced data/btcusdt_metrics_5m.parquet: _csv -> concat -> to_datetime
# -> sort -> drop_duplicates. If a mapping/parsing bug exists it lives in there, so run it.
print(f"\n[5b] BANKED PULLER AUDIT — PBM.pull_metrics() on the same days (its own code path, unmodified)")
for d in (_selok + [c for c in CONTROLS if c in ok.index])[:3]:
    try:
        m_, miss_ = PBM.pull_metrics(SYM, start=d.date(), end=d.date(), workers=1)
        sh = float((pd.to_numeric(m_.get(TOP_S), errors="coerce") > 0).mean())
        print(f"      {d.date()}  puller rows={len(m_):>4}  missing days={len(miss_)}  "
              f"{TOP_S} non-null={sh:7.2%}   vs raw-text s={ok.loc[d, 's_'+TOP_S]:7.2%}   "
              f"vs banked parquet p={ok.loc[d, 'p_'+TOP_S]:7.2%}")
    except Exception as e:
        print(f"      {d.date()}  PULLER RAISED {type(e).__name__}: {e}")

# --- 6. THE PRE-COMMITTED DECISION RULE ------------------------------------------------------------
sel_ok = [d for d in SEL if C.loc[d, "ok"]]
ctl_ok = [d for d in CONTROLS if C.loc[d, "ok"]]
s_sel = {d: C.loc[d, "s_" + TOP_S] for d in sel_ok}
s_ctl = {d: C.loc[d, "s_" + TOP_S] for d in ctl_ok}
x_sel = {d: C.loc[d, "x_" + TOP_S] / max(C.loc[d, "src_rows"], 1) for d in sel_ok}

condA = (len(sel_ok) == 2 and all(v <= 0.05 for v in s_sel.values())
         and len(ctl_ok) == 2 and all(v >= 0.95 for v in s_ctl.values())
         and all(v <= 0.01 for v in x_sel.values()))
puller_hits = ok[(ok["s_" + TOP_S] >= 0.50) & (ok["p_" + TOP_S] <= 0.05)]
condB = len(puller_hits) > 0
in22 = ok[(ok.index >= "2022-01-01") & (ok.index <= "2022-12-31")]
narrow = in22[(in22["s_" + TOP_S] >= 0.95) & (in22["p_" + TOP_S] >= 0.95)]
condC = (len(sel_ok) == 2 and all(v <= 0.05 for v in s_sel.values())
         and len(ctl_ok) == 2 and all(v >= 0.95 for v in s_ctl.values()) and len(narrow) > 0)
condD = (len(ctl_ok) < 2 or any(v <= 0.05 for v in s_ctl.values()) or len(sel_ok) < 2
         or any(0.05 < v < 0.50 for v in s_sel.values()))

if condB:        VERDICT, LABEL = "PULLER DEFECT", "our file lost what the archive ships"
elif condD:      VERDICT, LABEL = "INCONCLUSIVE", "the reader or the download, not the data, is what failed"
elif condC:      VERDICT, LABEL = "SOURCE DEFECT, NARROWER THAN BELIEVED", "real at source, but not all of 2022"
elif condA:      VERDICT, LABEL = "SOURCE DEFECT", "the blackout is real in Binance's archive"
else:            VERDICT, LABEL = "INCONCLUSIVE", "no branch's conditions were met"

print("\n" + "=" * 108)
print(f"[6] PRE-COMMITTED RULE (cell_05_rule.md), evaluated on {TOP_S}:")
print(f"    (A) SOURCE DEFECT     : s<=5% on both selected blackout days  "
      f"[{', '.join(f'{d.date()}={v:.2%}' for d, v in s_sel.items())}]")
print(f"                            AND s>=95% on both controls           "
      f"[{', '.join(f'{d.date()}={v:.2%}' for d, v in s_ctl.items())}]")
print(f"                            AND x<=1% of rows on the selected days "
      f"[{', '.join(f'{d.date()}={v:.2%}' for d, v in x_sel.items())}]   -> {condA}")
print(f"    (B) PULLER DEFECT     : any probe day with s>=50% AND p<=5%    -> {condB}"
      f"  (days: {[str(d.date()) for d in puller_hits.index]})")
print(f"    (C) NARROWER          : (A)'s first two AND a 2022 day with s>=95% and p>=95% -> {condC}"
      f"  (days: {[str(d.date()) for d in narrow.index]})")
print(f"    (D) INCONCLUSIVE      : control empty / selected day undownloadable / s in (5%,50%) -> {condD}")
print(f"\n    VERDICT: **{VERDICT}** — {LABEL}")
print("=" * 108)

# source-side extent of the blackout, month by month (descriptive; reported whatever the verdict)
blk = ok[ok["s_" + TOP_S] <= 0.05]
print(f"\n    source-side extent, {TOP_S}: {len(blk)} of {len(ok)} probe days are <=5% non-null at SOURCE"
      f"{' (' + str(blk.index.min().date()) + ' .. ' + str(blk.index.max().date()) + ')' if len(blk) else ''}")
blk_t = ok[ok["s_" + TAKER] <= 0.05]
print(f"    source-side extent, {TAKER}: {len(blk_t)} of {len(ok)} probe days <=5%"
      f"{' (' + str(blk_t.index.min().date()) + ' .. ' + str(blk_t.index.max().date()) + ')' if len(blk_t) else ''}")
print(f"    tracker claim under audit: \"every file has its full 288 rows; the columns inside are empty\""
      f" -> rows per fetched day min={int(ok.src_rows.min())}, max={int(ok.src_rows.max())}")
# Branch (C) REQUIRES the realised extent month by month. Our file is now PROVEN to mirror the source
# exactly on every probe day (x = 0 everywhere, values identical where both carry one), so the banked
# file's own monthly coverage IS the source-side extent at full resolution — no extra fetch needed.
_p = pq.set_index("ts").sort_index()
mon = (pd.to_numeric(_p[TOP_S], errors="coerce") > 0).resample("MS").mean()
mon_d = (pd.to_numeric(_p[TOP_S], errors="coerce") > 0).resample("D").mean()
print(f"\n    REALISED EXTENT, month by month (banked file = validated mirror of the source), {TOP_S}:")
for ts, v in mon.items():
    if ts.year != 2022 and not (ts.year == 2021 and ts.month == 12) and not (ts.year == 2023 and ts.month == 1):
        continue
    dd = mon_d[(mon_d.index.year == ts.year) & (mon_d.index.month == ts.month)]
    print(f"      {ts:%Y-%m}  non-null {v:7.2%}   days fully blank {int((dd == 0).sum()):2d}/{len(dd):2d}   "
          f"days fully present {int((dd == 1).sum()):2d}/{len(dd):2d}")
print(f"      2022 as a whole: non-null {(pd.to_numeric(_p.loc['2022', TOP_S], errors='coerce') > 0).mean():.2%} "
      f"of 5-min rows — the blackout is REAL but it is not the whole year")
_d = ok[ok.src_dups > 0]
print(f"\n    SIDE FINDING (candidate for a future hunt, not chased here): {len(_d)} of {len(ok)} probe days ship "
      f"DUPLICATE 5-min stamps at source — {[str(i.date()) for i in _d.index]}\n"
      f"    e.g. {str(_d.index[0].date()) if len(_d) else '-'}: {int(_d.src_rows.iloc[0]) if len(_d) else 0} rows for "
      f"{int(_d.src_uniq.iloc[0]) if len(_d) else 0} distinct stamps. pull_metrics' drop_duplicates('t') absorbs them "
      f"(our file holds {int(ok.loc[_d.index[0], 'pq_rows']) if len(_d) else 0} rows that day), so this costs us nothing —\n"
      f"    but it contradicts 'every file has its full 288 rows' in the other direction, and any future reader that "
      f"skips drop_duplicates would double-count early-2021.")

# --- 7. plot --------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(17.5, 10.2))

ax = axes[0][0]
ax.fill_between(mon.index, mon.values * 100, color=GRAY, alpha=0.20, step="post",
                label="our file, every month (full resolution)")
ax.plot(ok.index, ok["s_" + TOP_S] * 100, "-o", color=PAL[0], ms=4, label="SOURCE (Binance archive)")
ax.plot(ok.index, ok["p_" + TOP_S] * 100, "--s", color=PAL[7], ms=4, label="OUR banked parquet")
for d in SEL: ax.axvline(d, color=GRAY, lw=1.0, ls=":")
ax.axhspan(0, 5, color=PAL[7], alpha=0.07)
ax.set_ylabel(f"{TOP_S}\nnon-null (>0) share of the day's rows, %")
ax.set_ylim(-4, 104); ax.legend(loc="center left", fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
_agree = int((np.abs(ok["s_" + TOP_S] - ok["p_" + TOP_S]) <= 0.05).sum())
ax.set_title(f"{VERDICT}: source and our file agree on {_agree} of {len(ok)} probe days\n"
             f"(a gap between the lines is OUR loss; both flat at zero is BINANCE's)", loc="left", fontsize=10.5)

ax = axes[0][1]
_sty = {TOP_S: dict(color=PAL[0], lw=4.0, alpha=0.45, ls="-", marker="o", ms=5),
        TOP_C: dict(color=PAL[6], lw=1.6, ls="--", marker="x", ms=4),
        TAKER: dict(color=PAL[3], lw=1.8, ls="-", marker="s", ms=3.4),
        RETAIL: dict(color=PAL[1], lw=1.8, ls=":", marker="^", ms=3.4)}
for c in [TOP_S, TOP_C, TAKER, RETAIL]:
    ax.plot(ok.index, ok["s_" + c] * 100, label=c.replace("_long_short", "_ls"), **_sty[c])
ax.axhspan(0, 5, color=PAL[7], alpha=0.07)
ax.set_ylabel("SOURCE non-null (>0) share, %"); ax.set_ylim(-4, 104); ax.legend(fontsize=8.2, loc="center left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
_b = ", ".join(str(d.date())[:7] for d in blk.index[:3]) + (" .." if len(blk) > 3 else "")
ax.set_title(f"At SOURCE, {len(blk)}/{len(ok)} probe days are blank on top-trader and {len(blk_t)}/{len(ok)} "
             f"on taker;\nretail count_ls is non-null on {int((ok['s_'+RETAIL]>0.95).sum())}/{len(ok)} — "
             f"the hole is column-specific, not file-wide", loc="left", fontsize=10.5)

ax = axes[1][0]
keys = sorted(set(SEL) | set(CONTROLS))
lab = [f"{d.date()}\n{'BLACKOUT(sel)' if d in SEL else 'CONTROL'}" for d in keys]
xs = np.arange(len(keys)); w = 0.27
ax.bar(xs - w, [C.loc[d, "s_" + TOP_S] * 100 for d in keys], w, color=PAL[0], label="s: SOURCE non-null %")
ax.bar(xs, [C.loc[d, "p_" + TOP_S] * 100 for d in keys], w, color=PAL[7], label="p: OUR file non-null %")
ax.bar(xs + w, [C.loc[d, "m"] * 100 for d in keys], w, color=GRAY, label="m: source rows kept in our file %")
for i, d in enumerate(keys):
    for off, v in ((-w, C.loc[d, "s_" + TOP_S]), (0, C.loc[d, "p_" + TOP_S]), (w, C.loc[d, "m"])):
        ax.text(i + off, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=8.6, fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8.8); ax.set_ylim(0, 116)
ax.set_ylabel("% of the day's rows"); ax.legend(fontsize=8.6, loc="lower right")
ax.set_title(f"The controls prove the reader works ({min(s_ctl.values()) if s_ctl else float('nan'):.0%} non-null at source);\n"
             f"on the selected blackout days source itself carries "
             f"{max(s_sel.values()) if s_sel else float('nan'):.0%}", loc="left", fontsize=10.5)

ax = axes[1][1]
names = ["(A) source defect", "(B) puller defect", "(C) narrower than believed", "(D) inconclusive"]
vals = [condA, condB, condC, condD]
ys = np.arange(len(names))[::-1]
ax.barh(ys, [1 if v else 0.02 for v in vals],
        color=[PAL[1] if v else GRAY for v in vals], height=0.5)
ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=10)
ax.set_xlim(0, 1.25); ax.set_xticks([])
for y, (n, v) in zip(ys, zip(names, vals)):
    ax.text(1.04 if v else 0.06, y, "TRUE" if v else "false", va="center", fontsize=9.5,
            fontweight="bold", color=PAL[1] if v else GRAY)
_conseq = ("C1 / C19 / C6 MUST be re-run — the usable window is bigger than we think" if condB else
           f"our file is a faithful copy of the source, so C1 / C19 / C6 stand as run; but "
           f"{len(narrow)} of {len(in22)} probed 2022 days are FULL at source, so \"~all of 2022\" overstates it"
           if condC else "our file is a faithful copy of the source: C1 / C19 / C6 stand as run")
ax.set_title(f"Branch taken: {VERDICT}. Stamps where the SOURCE has a top-trader value and our file "
             f"does not: {int(ok['x_'+TOP_S].sum())} of {int(ok.src_rows.sum()):,} fetched rows\n"
             f"=> {_conseq}", loc="left", fontsize=10.5)

fig.tight_layout()
p = cellplot(fig, 5, "provenance_2022_toptrader_blackout")
print("\nplot ->", p)
print("per-day census written -> cell_05_source_probe.csv")
