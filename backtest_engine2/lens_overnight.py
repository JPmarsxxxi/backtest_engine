"""
Lens-directed measurement batch — 2026-08-18/19.
LEDGER: METHOD trials, discovery sample only (<= 2024-12-31). Sealed holdout untouched. K unaffected.

Measures, in order:
  1. A02 (economist unfinished business): overnight return | same-day intraday vol, with a REAL
     cost measurement from ftmo_equity_spread_profile, and stale-open contamination removed.
  2. Frequency x severity split of A02        (underwriter F2 / statistician F7)
  3. Effective sample size of A02             (statistician F3)
  4. Noise floor for the searched grid        (signal-processing F1)
  5. Stale-open rate by decade                (historian EDA2 -- wanted by 3 lenses)
  6. Mean pairwise correlation by sub-period  (historian EDA3)
  7. #024 re-asked as a SIZE claim, not a mean (flow F1)
Every section is independently guarded; a failure in one does not stop the rest.
"""
import io, os, sys, traceback
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT  = r"C:\Users\User\finding-alphas\overnight_results.md"
CUTOFF = pd.Timestamp("2024-12-31")

_buf = []
def say(s=""):
    print(s)
    _buf.append(str(s))
    with io.open(OUT, "w", encoding="utf-8") as f:   # rewrite each time: partials survive a crash
        f.write("\n".join(_buf) + "\n")

def section(title):
    say(); say("---"); say(); say("## " + title); say()

say("# Lens measurement batch — 2026-08-18/19")
say()
say("**LEDGER: METHOD trials.** Discovery sample only (<= 2024-12-31). The sealed holdout is not")
say("touched by anything here and `K` is unaffected. These are measurements, not crossings.")

# ---------------------------------------------------------------- load
eq = pd.read_parquet(os.path.join(DATA, "ftmo_equities.parquet"))
eq.index = pd.to_datetime(eq.index)
names = sorted({c[0] for c in eq.columns})
say()
say(f"Equity panel: {eq.shape[0]} rows x {len(names)} names, "
    f"{eq.index.min().date()} .. {eq.index.max().date()}")

# ============================================================ 1. A02
try:
    section("1. A02 — overnight return conditioned on same-day intraday vol (economist)")
    say("#041: **+17.77 bp, t +3.11, n=3232**, died at 2.78x on a *banked estimate* of 6.40 bp cost.")
    say("Re-measured here with (a) stale opens removed, (b) a real per-symbol spread.")
    say()

    rows = []
    for n in names:
        try:
            o = eq[(n, "open")]; h = eq[(n, "high")]; l = eq[(n, "low")]; c = eq[(n, "close")]
        except KeyError:
            continue
        d = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna()
        d = d[d.index <= CUTOFF]
        if len(d) < 500:
            continue
        pc = d["c"].shift(1)
        d["stale"] = (d["o"] == pc)
        # same-day intraday vol (open->close range), and the NEXT overnight return
        d["ivol"]  = (d["h"] - d["l"]) / d["c"] * 1e4                    # bp, day t
        d["on"]    = (d["o"].shift(-1) / d["c"] - 1.0) * 1e4            # bp, close t -> open t+1
        d["stale_next"] = d["stale"].shift(-1).fillna(True)
        d["name"] = n
        rows.append(d[["name", "ivol", "on", "stale_next"]])
    panel = pd.concat(rows).dropna()
    say(f"pooled rows before filtering: {len(panel):,}")

    clean = panel[~panel["stale_next"]].copy()
    say(f"after removing stale opens:   {len(clean):,}  "
        f"({100*(1-len(clean)/len(panel)):.1f}% dropped)")
    say()

    def qtable(df, label):
        df = df.copy()
        df["q"] = df.groupby("name")["ivol"].transform(
            lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
        g = df.dropna(subset=["q"]).groupby("q")["on"]
        t = pd.DataFrame({"n": g.size(), "mean_bp": g.mean(), "sd": g.std()})
        t["t"] = t["mean_bp"] / (t["sd"] / np.sqrt(t["n"]))
        say(f"**{label}** — overnight return (bp) by same-day intraday-vol quintile")
        say()
        say("| ivol quintile | n | mean bp | t |")
        say("|---|---:|---:|---:|")
        for q, r in t.iterrows():
            say(f"| q{int(q)} | {int(r['n']):,} | {r['mean_bp']:+.2f} | {r['t']:+.2f} |")
        say()
        return t

    t_all   = qtable(panel, "WITH stale opens (as #041 measured it)")
    t_clean = qtable(clean, "STALE OPENS REMOVED")

    top_all, top_cl = t_all.iloc[-1], t_clean.iloc[-1]
    say(f"Top-quintile effect: **{top_all['mean_bp']:+.2f} bp (t {top_all['t']:+.2f})** with stale "
        f"opens, **{top_cl['mean_bp']:+.2f} bp (t {top_cl['t']:+.2f})** without.")
    A02_EDGE = float(abs(top_cl["mean_bp"]))
    A02_N    = int(top_cl["n"])
except Exception:
    say("```"); say(traceback.format_exc()); say("```")
    A02_EDGE, A02_N, clean, t_clean = None, None, None, None

# ============================================================ cost
try:
    section("1b. The cost measurement A02 never got")
    sp = pd.read_parquet(os.path.join(DATA, "ftmo_equity_spread_profile.parquet"))
    say(f"spread profile: {sp.shape[0]} rows, {sp['symbol'].nunique()} symbols, "
        f"ny_hour {sp['ny_hour'].min()}..{sp['ny_hour'].max()}")
    say()
    close_h = sp[sp["ny_hour"].between(15, 16)].groupby("symbol")["median_half_bp"].median()
    open_h  = sp[sp["ny_hour"].between(9, 10)].groupby("symbol")["median_half_bp"].median()
    rt = (close_h + open_h).dropna()
    say(f"Round trip = half-spread at entry (NY 15-16, close) + at exit (NY 9-10, open).")
    say()
    say(f"| | bp |")
    say(f"|---|---:|")
    say(f"| median round trip across {len(rt)} symbols | **{rt.median():.2f}** |")
    say(f"| 25th pct (cheapest quartile) | {rt.quantile(.25):.2f} |")
    say(f"| 75th pct | {rt.quantile(.75):.2f} |")
    say(f"| #041's banked ESTIMATE | 6.40 |")
    say()
    if A02_EDGE:
        for label, cost in [("median", rt.median()), ("cheapest quartile", rt.quantile(.25)),
                            ("banked estimate", 6.40)]:
            say(f"- edge/cost on **{label}** cost ({cost:.2f} bp): "
                f"**{A02_EDGE/cost:.2f}x**  (bar is 5x)")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 2. freq x severity
try:
    section("2. Frequency x severity — the split neither lens could compute before")
    say("Underwriter F2 / statistician F7: a mean bp figure is frequency x severity already collapsed.")
    say()
    d = clean.copy()
    d["q"] = d.groupby("name")["ivol"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    d = d.dropna(subset=["q"])
    say("| ivol quintile | n | win rate | mean WIN bp | mean LOSS bp | mean bp |")
    say("|---|---:|---:|---:|---:|---:|")
    for q, g in d.groupby("q"):
        w, l = g[g["on"] > 0]["on"], g[g["on"] <= 0]["on"]
        say(f"| q{int(q)} | {len(g):,} | {100*len(w)/len(g):.1f}% | "
            f"{w.mean():+.1f} | {l.mean():+.1f} | {g['on'].mean():+.2f} |")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 3. effective n
try:
    section("3. Effective sample size (statistician F3)")
    say("Row counts flatter you. Overlapping/correlated observations mean effective n << row count.")
    say()
    d = clean.copy()
    d["q"] = d.groupby("name")["ivol"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    top = d[d["q"] == d["q"].max()]
    wide = top.pivot_table(index=top.index, columns="name", values="on")
    cm = wide.corr().values
    rbar = (np.nansum(cm) - np.trace(cm)) / (cm.shape[0]**2 - cm.shape[0])
    n_rows = len(top)
    n_days = top.index.nunique()
    k = wide.shape[1]
    n_eff = n_rows / (1 + (k - 1) * max(rbar, 0))
    say(f"| | |")
    say(f"|---|---:|")
    say(f"| rows in top quintile | {n_rows:,} |")
    say(f"| distinct DAYS | {n_days:,} |")
    say(f"| names | {k} |")
    say(f"| mean pairwise corr of same-day overnight returns | **{rbar:.3f}** |")
    say(f"| **effective n** (cross-sectional clustering) | **{n_eff:,.0f}** |")
    say()
    say(f"Deflation factor on the t-stat: **{np.sqrt(n_eff/n_rows):.3f}x** "
        f"— a t of +3.11 becomes ~**{3.11*np.sqrt(n_eff/n_rows):+.2f}**.")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 4. noise floor
try:
    section("4. Noise floor for the searched grid (signal-processing F1)")
    say("Expected maximum |t| from pure noise at this trial count, vs what we observed.")
    say()
    for cells in [5, 25, 224]:
        exp_max = np.sqrt(2*np.log(cells))
        say(f"- {cells:>3} cells -> expected max |t| under noise ~ **{exp_max:.2f}**")
    say()
    say("(#041 measured this once: best t across 224 cells was +1.98 vs ~2.2 expected. "
        "It should be routine.)")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 5. stale open by decade
try:
    section("5. Stale-open rate by decade (historian EDA2 — wanted by 3 lenses)")
    say("Permanent name-level quirk, or an artifact that stopped when quoting went electronic?")
    say("**Decides whether the panel's early history is usable at all.**")
    say()
    recs = {}
    for n in names:
        try:
            o, c = eq[(n, "open")], eq[(n, "close")]
        except KeyError:
            continue
        d = pd.DataFrame({"o": o, "c": c}).dropna()
        d = d[d.index <= CUTOFF]
        if len(d) < 500: continue
        st = (d["o"] == d["c"].shift(1))
        recs[n] = st.groupby((d.index.year // 10) * 10).mean()
    S = pd.DataFrame(recs).T
    say("| decade | names | median stale-open rate | min | max |")
    say("|---|---:|---:|---:|---:|")
    for dec in sorted(S.columns):
        col = S[dec].dropna()
        if len(col) == 0: continue
        say(f"| {int(dec)}s | {len(col)} | **{100*col.median():.1f}%** | "
            f"{100*col.min():.1f}% | {100*col.max():.1f}% |")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 6. corr by sub-period
try:
    section("6. Mean pairwise correlation by sub-period (historian EDA3)")
    say("Pooled figure is **0.305** across 1970-2024. A 55-year average is not a number.")
    say()
    px = pd.DataFrame({n: eq[(n, "close")] for n in names if (n, "close") in eq.columns})
    px = px[px.index <= CUTOFF]
    ret = px.pct_change(fill_method=None)
    say("| decade | names w/ data | mean pairwise corr |")
    say("|---|---:|---:|")
    for dec, g in ret.groupby((ret.index.year // 10) * 10):
        g = g.dropna(axis=1, thresh=int(len(g)*0.8))
        if g.shape[1] < 5: continue
        cm = g.corr().values
        rbar = (np.nansum(cm) - np.trace(cm)) / (cm.shape[0]**2 - cm.shape[0])
        say(f"| {int(dec)}s | {g.shape[1]} | **{rbar:.3f}** |")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

# ============================================================ 7. COT as a size claim
try:
    section("7. #024 re-asked as a SIZE claim, not a mean (flow F1)")
    say("Flow F1: positioning is not a direction signal, it is a **fragility** signal — it predicts")
    say("the SIZE of the move if something forces the exit. #024 tested it as a conditional mean.")
    say()
    cot = pd.read_parquet(os.path.join(DATA, "cot_legacy.parquet"))
    cot["report_date"] = pd.to_datetime(cot["report_date"])
    cot = cot[cot["report_date"] <= CUTOFF]
    cot["net_nc"] = cot["noncomm_positions_long_all"] - cot["noncomm_positions_short_all"]
    cot["net_pct_oi"] = cot["net_nc"] / cot["open_interest_all"].replace(0, np.nan)
    say(f"COT: {len(cot):,} rows, {cot['symbol'].nunique()} symbols, "
        f"{cot['report_date'].min().date()} .. {cot['report_date'].max().date()}")
    say()

    px = pd.read_parquet(os.path.join(DATA, "ftmo_daily.parquet"))
    px["date"] = pd.to_datetime(px["date"])
    px = px[px["date"] <= CUTOFF]
    say(f"price panel: {len(px):,} rows, {px['symbol'].nunique()} symbols")
    say()

    # z-score positioning per symbol, then look at forward |move| and realised vol by z bucket
    out = []
    for sym, g in cot.groupby("symbol"):
        g = g.sort_values("report_date").set_index("report_date")
        z = (g["net_pct_oi"] - g["net_pct_oi"].rolling(156, min_periods=52).mean()) / \
             g["net_pct_oi"].rolling(156, min_periods=52).std()
        p = px[px["symbol"] == sym].sort_values("date").set_index("date")["close"]
        if len(p) < 300 or z.notna().sum() < 50:
            continue
        pw = p.resample("W-TUE").last()
        fwd_abs = (pw.shift(-4) / pw - 1.0).abs() * 100          # |4-week move|, %
        fwd_sd  = pw.pct_change(fill_method=None).rolling(4).std().shift(-4) * 100
        j = pd.DataFrame({"z": z}).join(pd.DataFrame({"fa": fwd_abs, "fs": fwd_sd}), how="inner").dropna()
        if len(j) < 50: continue
        j["symbol"] = sym
        out.append(j)

    if out:
        J = pd.concat(out)
        J["bucket"] = pd.cut(J["z"], [-99, -2, -1, 1, 2, 99],
                             labels=["<-2 (crowded short)", "-2..-1", "-1..1 (normal)",
                                     "1..2", ">2 (crowded long)"])
        say(f"pooled: {len(J):,} symbol-weeks across {J['symbol'].nunique()} symbols")
        say()
        say("**SIZE, not direction** — forward 4-week |move| and realised vol by positioning extreme")
        say()
        say("| positioning z | n | mean fwd \\|move\\| % | median | fwd realised vol % |")
        say("|---|---:|---:|---:|---:|")
        for b, g in J.groupby("bucket", observed=True):
            say(f"| {b} | {len(g):,} | **{g['fa'].mean():.2f}** | {g['fa'].median():.2f} | "
                f"{g['fs'].mean():.2f} |")
        say()
        norm = J[J["bucket"] == "-1..1 (normal)"]["fa"].mean()
        ext  = J[J["bucket"].isin(["<-2 (crowded short)", ">2 (crowded long)"])]["fa"].mean()
        say(f"Extreme vs normal positioning: **{ext:.2f}%** vs **{norm:.2f}%** "
            f"= **{ext/norm:.2f}x** the forward move size.")
        say()
        say("For contrast, the MEAN test #024 actually ran (signed forward return):")
        say()
        say("| positioning z | n | mean fwd return % | t |")
        say("|---|---:|---:|---:|")
        Js = []
        for sym, g in cot.groupby("symbol"):
            g = g.sort_values("report_date").set_index("report_date")
            z = (g["net_pct_oi"] - g["net_pct_oi"].rolling(156, min_periods=52).mean()) / \
                 g["net_pct_oi"].rolling(156, min_periods=52).std()
            p = px[px["symbol"] == sym].sort_values("date").set_index("date")["close"]
            if len(p) < 300 or z.notna().sum() < 50: continue
            pw = p.resample("W-TUE").last()
            fr = (pw.shift(-4) / pw - 1.0) * 100
            k = pd.DataFrame({"z": z}).join(pd.DataFrame({"fr": fr}), how="inner").dropna()
            if len(k) < 50: continue
            Js.append(k)
        K = pd.concat(Js)
        K["bucket"] = pd.cut(K["z"], [-99, -2, -1, 1, 2, 99],
                             labels=["<-2 (crowded short)", "-2..-1", "-1..1 (normal)",
                                     "1..2", ">2 (crowded long)"])
        for b, g in K.groupby("bucket", observed=True):
            t = g["fr"].mean() / (g["fr"].std() / np.sqrt(len(g)))
            say(f"| {b} | {len(g):,} | {g['fr'].mean():+.2f} | {t:+.2f} |")
    else:
        say("No symbol had both COT and price coverage — symbol keys likely differ between sources.")
        say(f"COT symbols (sample): {sorted(cot['symbol'].unique())[:12]}")
        say(f"Price symbols (sample): {sorted(px['symbol'].unique())[:12]}")
except Exception:
    say("```"); say(traceback.format_exc()); say("```")

say()
say("---")
say()
say("*End of batch. All measurements on the discovery sample; the sealed holdout was not opened.*")
print("\nWROTE", OUT)
