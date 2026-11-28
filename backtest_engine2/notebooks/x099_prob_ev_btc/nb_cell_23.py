# =================================================================================================
# x099 CELL 23 — THE STAMP FIX.  Our history is dated 5 minutes before the data existed.
#
# Verified against Binance's live API (2026-09-06):
#     parquet shifted +1 bar : corr 0.999990        pq[00:00]=0.958994   api[00:05]=0.9589
#     parquet shifted +0 bars: corr 0.979502        pq[00:05]=0.957837   api[00:10]=0.9577
#     => pq[t] = api[t+5min].  The file stamps each observation 5 minutes BEFORE Binance publishes it.
#
# Chained through our pipeline: F[H] = the 5-min bar at H:55 (resample('1h').last()), then lagged
# one hour, so we act at H+1:00 on a value genuinely published ~H+1:00 and readable ~H+1:04 (the API
# itself runs ~3.9 min behind its own stamp). That is a ~4-minute peek. Small, real, and not ours.
#
# THE FIX: shift the 5-min series FORWARD before resampling, so a value is labelled at the time it
# was actually available.
#     shift 0  what every cell so far used                    (~4 min look-ahead)
#     shift 1  +5 min — corrects the stamp itself             (honest)
#     shift 2  +10 min — stamp AND the API's own publish lag  (conservative)
#
# EXPECTATION, stated before running: nothing should move. Cell 10 gate 1 measured lags of 1, 2 and
# 4 HOURS and retained 90-100% of IC at 4h. A 5-10 minute correction is ~50x smaller than a delay
# the signal already survived. If something DOES move materially, that would mean the signal lives
# in the last few minutes of information, which would contradict cell 10 and kill it.
#
# PASS: the shift-1 and shift-2 shrunk edges stay within 15% of shift-0 for the headline rules.
# FAIL: a material drop -> the arc has been reading a 4-minute peek and everything downstream is void.
#
# NO NEW TRIALS — the same three rules, re-priced on honest timestamps. Total stays 1,130.
# Reuses cell 22 (run22, belief, _FCACHE, Q_IN, HF, LAMS22), cell 20 (bayes_filter, run_bayes),
# cell 9 (m, variants), cell 12 (shrink, tau), cell 1. TRAIN only.
# =================================================================================================
SHIFTS = [0, 1, 2]
_VAR_BACKUP = VAR["retail_ls"]

# cell 21 rebound the global `m` (shrink returned into it at module level), so the metrics frame is
# gone. Reload it here rather than trust the kernel. Single-letter globals in a shared kernel: noted.
_MET = pd.read_parquet(os.path.join(DATA, "btcusdt_metrics_5m.parquet"),
                       columns=["create_time", "count_long_short_ratio"])
_MET = _MET.set_index(pd.to_datetime(_MET["create_time"], utc=True)).sort_index()
print(f"metrics reloaded: {len(_MET):,} rows  {_MET.index.min()} -> {_MET.index.max()}")

print("=" * 118)
print("THE SERIES, RE-STAMPED")
print("=" * 118)
BUILT = {}
for s in SHIFTS:
    ser = _MET["count_long_short_ratio"].shift(s).resample("1h").last().reindex(grid)
    BUILT[s] = variants(ser)
    a = BUILT[s]["z7"].values
    b = BUILT[0]["z7"].values
    ok = np.isfinite(a) & np.isfinite(b)
    print(f"  shift {s} (+{5*s:>2} min)   non-null {np.isfinite(a).sum():>7,}   "
          f"corr with shift-0 z7 {np.corrcoef(a[ok], b[ok])[0,1]:.6f}   "
          f"sign agreement {(np.sign(a[ok])==np.sign(b[ok])).mean():.2%}")

# =================================================================================================
# RE-PRICE THE HEADLINE RULES
# =================================================================================================
print("\n" + "=" * 118)
print("THE THREE RULES THAT MATTER, ON EACH STAMP")
print("=" * 118)
print(f"{'rule':>34}{'shift':>7}{'n':>7}{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}"
      f"{'shrunk':>9}{'p(>0)':>8}{'vs shift0':>11}")

rows = []
for s in SHIFTS:
    VAR["retail_ls"] = BUILT[s]
    _FCACHE.clear()                        # cell 22's belief cache is keyed only by lambda

    # 1. cell 20 corner (rule B): lambda 1, q 0.50, fixed 12h slots
    r1 = run_bayes(12, 1.0, 0.50)
    # 2. cell 20 best: lambda 0.995, q 0.90, fixed 12h slots
    r2 = run_bayes(12, 0.995, 0.90)
    # 3. cell 22 best: lambda 1.0, q_out 0.65, MAXH 48, signal-driven exit
    r3 = run22(1.0, 0.65, 48)

    for nm, r in [("cell20 corner  lam1 q.50", r1),
                  ("cell20 best    lam.995 q.90", r2),
                  ("cell22 best    lam1 qout.65 MAX48", r3)]:
        if r is None:
            print(f"{nm:>34}{s:>7}{'no trades':>30}")
            continue
        rows.append({"rule": nm, "shift": s, **{k: v for k, v in r.items()
                                                if not isinstance(v, (list, np.ndarray))}})
        print(f"{nm:>34}{s:>7}{r['n']:>7}{r['gross']:>9.2f}{r['cost']:>8.2f}{r['net']:>9.2f}"
              f"{r['net_t']:>7.2f}{r['shrunk']:>9.2f}{100*r['p_pos']:>7.1f}%", end="")
        base = [x for x in rows if x["rule"] == nm and x["shift"] == 0]
        if base and s > 0:
            d = r["shrunk"] - base[0]["shrunk"]
            print(f"{d:>+11.2f}")
        else:
            print(f"{'baseline':>11}")
    print()

VAR["retail_ls"] = _VAR_BACKUP
_FCACHE.clear()
S23 = pd.DataFrame(rows)

# =================================================================================================
# VERDICT
# =================================================================================================
print("=" * 118)
print("--- pre-committed decision rule ---")
worst = 0.0
for nm in S23.rule.unique():
    g = S23[S23.rule == nm].set_index("shift")
    b = g.loc[0].shrunk
    for s in [x for x in SHIFTS if x > 0 and x in g.index]:
        rel = (g.loc[s].shrunk - b) / abs(b) if b != 0 else np.nan
        worst = min(worst, rel) if np.isfinite(rel) else worst
        print(f"  {nm:>34}  shift {s}: {g.loc[s].shrunk:+.2f} vs {b:+.2f}  "
              f"({100*rel:+.1f}%)  p {100*g.loc[s].p_pos:.1f}%")
ok = worst > -0.15
print(f"\n  worst relative change across all rules and shifts : {100*worst:+.1f}%  (bar: -15%)")
print(f"  VERDICT: {'HOLDS — the 4-minute peek was not load-bearing' if ok else 'FAILS — the arc was reading a peek'}")
print("  Going forward the SPEC uses shift 2 (stamp + API publish lag). Conservative by choice.")
print("=" * 118)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))

rules = list(S23.rule.unique())
xx = np.arange(len(rules))
for i, s in enumerate(SHIFTS):
    v = [S23[(S23.rule == r) & (S23["shift"] == s)].shrunk.max() for r in rules]
    ax[0].bar(xx + (i - 1) * 0.26, v, width=0.26, color=PAL[i % len(PAL)],
              label=f"shift {s} (+{5*s} min)")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx)
ax[0].set_xticklabels([r.split()[0] + "\n" + r.split()[1] for r in rules], fontsize=7.5)
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("Does the 4-minute peek matter?\nbars level = it was not load-bearing")
ax[0].legend(frameon=False, fontsize=8)

a0 = BUILT[0]["z7"].values
a2 = BUILT[2]["z7"].values
ok2 = np.isfinite(a0) & np.isfinite(a2)
ax[1].scatter(a0[ok2][::20], a2[ok2][::20], s=5, alpha=.25, color=PAL[0])
lim = [np.nanpercentile(a0[ok2], 0.5), np.nanpercentile(a0[ok2], 99.5)]
ax[1].plot(lim, lim, color=GRAY, ls="--", lw=1.4)
ax[1].set_xlabel("z7 as we had it (shift 0)")
ax[1].set_ylabel("z7 honestly stamped (shift 2, +10 min)")
ax[1].set_title(f"The two series\ncorr {np.corrcoef(a0[ok2], a2[ok2])[0,1]:.5f}")

fig.tight_layout()
cellplot(fig, 23, "stamp_fix")
