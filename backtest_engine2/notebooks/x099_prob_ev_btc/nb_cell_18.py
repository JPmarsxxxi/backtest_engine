# =================================================================================================
# x099 CELL 18 — THE CHALLENGE, NOT THE BANKROLL.  Sizing to PASS, with retries allowed.
#
# Cells 16-17 answered "playing indefinitely, do we eventually go broke?" — ch22's question, and the
# right one for a bankroll you own. It is the WRONG question for a prop challenge you can re-enter.
#
#   RUIN          absorbing barrier at -DD, played forever. Optimal size -> as small as possible.
#   THE CHALLENGE reach +TARGET before -MAXDD, with no day worse than -DAILY, inside DAYS. Then a
#                 retry costs a FEE, not your life. Optimal size -> as large as the DAILY wall allows.
#
# These pull in opposite directions. Ruin says trade tiny; a race against a clock says cover the
# distance. Cell 16's f<=0.06 was minimising the wrong thing for this goal.
#
# WHAT ACTUALLY BINDS. Cell 16's realised paths never approached the -10% floor (worst 4.3% below
# initial at f=1.00) but breached the -5% DAILY limit 36 times at that size. So the daily wall, not
# the drawdown wall, is the real ceiling on size — and it is a FAT-TAIL question, which means it
# must be measured on real paths, not assumed normal.
#
# METHOD — no distributional assumption:
#   PRIMARY   every overlapping DAYS-long window of the REALISED trade sequence, replayed at size f.
#             Preserves the actual clustering, streaks and fat tails.
#   CHECK     iid bootstrap of the same trades. Destroys serial structure on purpose; if the two
#             disagree, the disagreement IS the serial-correlation effect.
#
# TWO EDGES, because cell 12 exists:
#   AS MEASURED    replay history as it happened.
#   HONEST EDGE    every trade shifted down by (raw mu - shrunk mu), so the mean is cell 12's
#                  posterior while the noise, streaks and tails stay exactly as observed.
#                  This is the number to plan on. The other is the optimistic bound.
#
# OUTPUT is p(pass), the reason for each failure, expected attempts = 1/p, and expected fee spend.
#
# NO NEW TRIALS — same 12 rules, scored against a different objective. Running total stays 1,014.
# Reuses cell 16 (inp, DD_TOTAL, DD_DAILY, TARGET), cell 17 (BEL), cell 1 (cellplot, PAL, GRAY).
# TRAIN only.
# =================================================================================================
DAYS = 30                 # challenge length, calendar days
FEE = 500.0               # cost of one attempt, currency units
ACCOUNT = 100_000.0       # nominal account
FS2 = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 4.00]
RNG = np.random.default_rng(7)
NBOOT = 4000

print("=" * 120)
print(f"RULES OF THE RACE:  +{100*TARGET:.0f}% target | -{100*DD_TOTAL:.0f}% total floor | "
      f"-{100*DD_DAILY:.0f}% daily | {DAYS} days | fee {FEE:.0f}")
print("  (FTMO variants differ — swing/normal, some without a time limit. These are the parameters;")
print("   change them here and every number below moves.)")
print("=" * 120)


def daily_series(k, honest):
    """Realised per-trade returns in bp, collapsed to one row per calendar day."""
    d = inp[k]
    net = d["net"].copy()
    if honest:
        net = net - (d["mu"] - BEL[k]["mu_p"])         # shift the mean, keep the shape
    s = pd.Series(net, index=grid[d["idx"]].normalize())
    return s.groupby(level=0).apply(list), s


def replay(day_lists, f):
    """One attempt. Returns 'pass' / 'dd' / 'daily' / 'timeout' by walking days in order."""
    eq = 1.0
    for trades in day_lists:
        day_start = eq
        for t in trades:
            eq *= (1.0 + f * t / 1e4)
            if eq <= 1.0 - DD_TOTAL:
                return "dd"
        if eq / day_start - 1.0 <= -DD_DAILY:
            return "daily"
        if eq >= 1.0 + TARGET:
            return "pass"
    return "timeout"


_EVCACHE = {}


def evaluate(k, f, honest):
    ck = (k, round(f, 4), honest)
    if ck in _EVCACHE:
        return _EVCACHE[ck]
    by_day, flat = daily_series(k, honest)
    days = list(by_day.index)
    lists = list(by_day.values)
    # PRIMARY — every overlapping DAYS-long window of real history
    out = []
    for i in range(len(days)):
        j = i
        while j < len(days) and (days[j] - days[i]).days < DAYS:
            j += 1
        if (days[min(j, len(days) - 1)] - days[i]).days < DAYS - 1 and j >= len(days):
            break
        out.append(replay(lists[i:j], f))
    hist = pd.Series(out).value_counts(normalize=True) if out else pd.Series(dtype=float)
    # CHECK — iid bootstrap with the same trades-per-day shape
    sizes = [len(x) for x in lists]
    pool = flat.values
    boot = []
    for _ in range(NBOOT):
        ll = [RNG.choice(pool, size=RNG.choice(sizes), replace=True) for _ in range(DAYS)]
        boot.append(replay(ll, f))
    bs = pd.Series(boot).value_counts(normalize=True)
    _EVCACHE[ck] = (hist, bs, len(out))
    return _EVCACHE[ck]


for honest in (False, True):
    print("\n" + "=" * 120)
    print(("HONEST EDGE — every trade shifted to cell 12's posterior mean (plan on this)" if honest
           else "AS MEASURED — history replayed as it happened (optimistic bound)"))
    print("=" * 120)
    print(f"{'win':>5}{'H':>4}{'rule':>6}{'f':>7}{'windows':>9}{'PASS':>8}{'fail dd':>9}"
          f"{'fail daily':>12}{'timeout':>9}{'boot PASS':>11}{'attempts':>10}{'exp fee':>10}")
    for k in [("z7", 12, "B"), ("z7", 12, "A"), ("z7", 6, "B"), ("z7", 6, "A")]:
        for f in FS2:
            h, b, nw = evaluate(k, f, honest)
            p = float(h.get("pass", 0.0))
            pb = float(b.get("pass", 0.0))
            att = (1.0 / p) if p > 0 else np.inf
            print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{f:>7.2f}{nw:>9}{100*p:>7.1f}%"
                  f"{100*float(h.get('dd',0)):>8.1f}%{100*float(h.get('daily',0)):>11.1f}%"
                  f"{100*float(h.get('timeout',0)):>8.1f}%{100*pb:>10.1f}%"
                  f"{att:>10.1f}{(att*FEE if np.isfinite(att) else np.inf):>10.0f}")
        print()

# =================================================================================================
# THE BEST DIAL SETTING
# =================================================================================================
print("=" * 120)
print("BEST SETTING PER RULE, on the HONEST edge")
print("=" * 120)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'best f':>9}{'p(pass)':>10}{'attempts':>10}"
      f"{'exp fee':>10}{'main failure':>16}")
best = []
for k in [("z7", 12, "B"), ("z7", 12, "A"), ("z7", 6, "B"), ("z7", 6, "A")]:
    rows = []
    for f in FS2:
        h, b, nw = evaluate(k, f, True)
        rows.append((f, float(h.get("pass", 0.0)), h))
    f_b, p_b, h_b = max(rows, key=lambda r: r[1])
    why = h_b.drop("pass", errors="ignore")
    main = why.idxmax() if len(why) else "-"
    att = (1 / p_b) if p_b > 0 else np.inf
    best.append({"k": k, "f": f_b, "p": p_b, "att": att, "main": main})
    print(f"{k[0]:>5}{k[1]:>4}{k[2]:>6}{f_b:>9.2f}{100*p_b:>9.1f}%{att:>10.1f}"
          f"{(att*FEE if np.isfinite(att) else np.inf):>10.0f}{str(main):>16}")

bb = max(best, key=lambda r: r["p"])
print("\n" + "=" * 120)
print("--- verdict ---")
print(f"  best: {bb['k'][0]} {bb['k'][1]}h rule {bb['k'][2]} at f = {bb['f']:.2f}")
print(f"  passes {100*bb['p']:.1f}% of 30-day attempts on the honest edge")
print(f"  expected attempts to pass ... {bb['att']:.1f}   expected fees ... {bb['att']*FEE:,.0f}")
print(f"  most common way it fails .... {bb['main']}")
print("  This is a DIFFERENT objective from cells 16-17. It says nothing about surviving a funded")
print("  account afterwards — ch22 still governs that, and the withdrawal trap still applies.")
print("=" * 120)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

for i, k in enumerate([("z7", 12, "B"), ("z7", 12, "A"), ("z7", 6, "B")]):
    for honest, ls in [(False, "--"), (True, "-")]:
        ps = [float(evaluate(k, f, honest)[0].get("pass", 0.0)) for f in FS2]
        ax[0].plot(FS2, [100 * p for p in ps], ls=ls, marker="o", ms=4, lw=2,
                   color=PAL[i % len(PAL)],
                   label=f"{k[0]} {k[1]}h {k[2]} {'honest' if honest else 'as measured'}")
ax[0].set_xlabel("position size f")
ax[0].set_ylabel("chance of passing in 30 days, %")
ax[0].set_title("Bigger is better — until the daily wall\nsolid = honest edge, dashed = as measured")
ax[0].legend(frameon=False, fontsize=7.5)

k = bb["k"]
modes = ["pass", "dd", "daily", "timeout"]
cols = [PAL[0], PAL[5], PAL[2], GRAY]
bottom = np.zeros(len(FS2))
for m, c in zip(modes, cols):
    v = [100 * float(evaluate(k, f, True)[0].get(m, 0.0)) for f in FS2]
    ax[1].bar(range(len(FS2)), v, bottom=bottom, color=c, label=m)
    bottom += np.array(v)
ax[1].set_xticks(range(len(FS2)))
ax[1].set_xticklabels([f"{f:.2f}" for f in FS2], fontsize=8)
ax[1].set_xlabel("position size f")
ax[1].set_ylabel("% of attempts")
ax[1].set_title(f"How each attempt ends — {k[0]} {k[1]}h {k[2]}, honest edge\nwhat replaces passing as f grows")
ax[1].legend(frameon=False, fontsize=8, ncol=4)

fig.tight_layout()
cellplot(fig, 18, "challenge_sizing")
