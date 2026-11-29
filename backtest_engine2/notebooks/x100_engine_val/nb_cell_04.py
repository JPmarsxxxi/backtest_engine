# =================================================================================================
# x100 CELL 4 — SINGLE-PATH ENGINE RUN.  *** THIS IS THE CELL THAT SPENDS VAL. ***
#
# Pre-registered in x099_prob_ev_btc/SPLITS.md on 2026-09-06, BEFORE this run:
#     PASS     VAL net edge > 0 with t > 2, AND VAL shrunk edge >= +5 bp/trade
#     PARTIAL  VAL net edge > 0 but t <= 2, OR shrunk edge in (0, +5)
#     FAIL     VAL net edge <= 0
# Authorised by the user; TEST (2023-12-06 -> 2024-07-31) and SEALED stay closed.
#
# HOW bp/TRADE IS DERIVED — stated BEFORE the run so it cannot be chosen after seeing the number.
#   A round trip is a maximal run of bars where the realized weight is non-zero, [i0 .. i1].
#   net_dollars = result.pnl[i0 .. i1].sum()
#       pnl is the first difference of equity, and the engine does `cash -= executed.sum() + tc`
#       (engine.py:245), so costs are ALREADY inside it — entry cost at i0, exit cost at i1, swap on
#       whichever rollover bars fall between.
#   notional    = |result.positions[i0]|   (the dollar position AFTER the entry trade)
#   net_bp      = net_dollars / notional * 1e4
#   gross_bp    = net_bp + (result.costs[i0..i1].sum() / notional * 1e4)
#
# SHRINKAGE uses tau = 12.20 bp, the empirical prior width estimated in x099 cell 12 from the spread
# of that arc's tradeable strategies. Imported as a CONSTANT, not re-fitted here — re-fitting it on
# VAL would be choosing the yardstick after seeing the result.
#
# WARMUP: start=panel.dates[212]. MIN_OBS=200 closed observations + HF=12 is the first bar the
# strategy may legally trade; the engine applies no warmup of its own (skills/05:118), so without
# this the metrics carry 212 dead bars.
#
# Engine API: Engine(data, strategy, costs, liquidity, initial_capital, cash_rate, borrow_rate);
#   .run(start, end, train_dates, test_dates) -> BacktestResult(equity_curve, returns, weights,
#   positions, trades, costs, unfilled, metadata).  Signatures verified live 2026-09-06.
# =================================================================================================
from backtest.engine import Engine

TAU = 12.20        # x099 cell 12 empirical prior width. NOT re-fitted on VAL.


def shrink_bp(net, se, cost, tau=TAU):
    """x099 cell 12: prior on the true NET edge is N(-cost, tau^2) — the rake argument, ch3 p.42."""
    lp, pp = 1.0 / se ** 2, 1.0 / tau ** 2
    mu = (net * lp + (-cost) * pp) / (lp + pp)
    sd = 1.0 / np.sqrt(lp + pp)
    return mu, sd, 1.0 - norm.cdf(0.0, mu, sd)


strat = CrowdFadeStrategy(ASSET)                 # FRESH — cell 2's _probe carries 28k bars of belief
eng = Engine(panel, strat, costs=costs, liquidity=liquidity, initial_capital=1_000_000.0)
res = eng.run(start=panel.dates[212])

print("=" * 112)
print("ENGINE RUN")
print("=" * 112)
print(f"  bars run ............. {len(res.equity_curve):,}   "
      f"{res.equity_curve.index.min()} -> {res.equity_curve.index.max()}")
print(f"  final equity ......... ${res.equity_curve.iloc[-1]:,.0f}  "
      f"(from ${res.metadata['initial_capital']:,.0f})")
assert float(res.unfilled.abs().sum().sum()) == 0.0, "unfilled trades — self-tracked position drifted"
print(f"  unfilled ............. 0.00 — no liquidity throttling, so the strategy's self-tracked")
print(f"                         position never drifted from what executed (cell 2 header)")

# --- round trips -------------------------------------------------------------------------------------
w = res.weights[ASSET].fillna(0.0)
pnl = res.pnl
cst = res.costs.sum(axis=1) if isinstance(res.costs, pd.DataFrame) else res.costs
pos = res.positions[ASSET]
px_r = prices[ASSET].reindex(w.index)

nz = (w.abs() > 1e-12).values
seg, i = [], 0
while i < len(nz):
    if nz[i]:
        j = i
        while j + 1 < len(nz) and nz[j + 1]:
            j += 1
        seg.append((i, j))
        i = j + 1
    else:
        i += 1

rows = []
for i0, i1 in seg:
    notional = abs(float(pos.iloc[i0]))
    if notional <= 0:
        continue
    net_d = float(pnl.iloc[i0:i1 + 1].sum())
    cost_d = float(cst.iloc[i0:i1 + 1].sum())
    side = float(np.sign(w.iloc[i0]))
    rows.append({"t": w.index[i0], "side": side, "hold_h": i1 - i0,
                 "net_bp": net_d / notional * 1e4,
                 "cost_bp": cost_d / notional * 1e4,
                 "gross_bp": (net_d + cost_d) / notional * 1e4,
                 "fwd_bp": (np.log(px_r.iloc[i1]) - np.log(px_r.iloc[i0])) * 1e4})
T = pd.DataFrame(rows).set_index("t")
T["period"] = np.where(T.index <= TRAIN_END, "TRAIN", np.where(T.index >= VAL0, "VAL", "?"))
assert (T.period != "?").all(), "a trade fell in the embargo"


def report(lbl, g):
    n = len(g)
    se = g.net_bp.std(ddof=1) / np.sqrt(n)
    t = g.net_bp.mean() / se
    mu, sd, p = shrink_bp(g.net_bp.mean(), se, g.cost_bp.mean())
    beta = g.side.mean() * g.fwd_bp.mean()
    sig = float(np.cov(g.side, g.fwd_bp, ddof=1)[0, 1])
    return {"period": lbl, "n": n, "hold_h": g.hold_h.median(), "pct_long": 100 * (g.side > 0).mean(),
            "gross": g.gross_bp.mean(), "cost": g.cost_bp.mean(), "net": g.net_bp.mean(),
            "t": t, "shrunk": mu, "p_pos": p, "beta": beta, "signal": sig}


R = pd.DataFrame([report(k, T[T.period == k]) for k in ["TRAIN", "VAL"]])
print("\n" + "=" * 112)
print("RESULTS — reported SEPARATELY, as agreed")
print("=" * 112)
print(f"{'period':>8}{'n':>7}{'hold':>7}{'%long':>7}{'gross':>9}{'cost':>8}{'net':>9}"
      f"{'t':>7}{'shrunk':>9}{'p(>0)':>9}{'BETA':>9}{'SIGNAL':>9}")
for _, r in R.iterrows():
    print(f"{r.period:>8}{r.n:>7.0f}{r.hold_h:>7.0f}{r.pct_long:>6.0f}%{r.gross:>9.2f}"
          f"{r.cost:>8.2f}{r.net:>9.2f}{r.t:>7.2f}{r.shrunk:>9.2f}{100*r.p_pos:>8.1f}%"
          f"{r.beta:>9.2f}{r.signal:>9.2f}")
print("\n  BETA   = mean(side) x mean(move) — free from an index fund, not from the signal")
print("  SIGNAL = cov(side, move) — the part that needed the crowd feature")

# --- the pre-registered verdict ------------------------------------------------------------------------
v = R[R.period == "VAL"].iloc[0]
if v.net <= 0:
    verdict = "FAIL"
elif v.t > 2 and v.shrunk >= 5.0:
    verdict = "PASS"
else:
    verdict = "PARTIAL"
print("\n" + "=" * 112)
print("PRE-REGISTERED VERDICT  (SPLITS.md, written 2026-09-06 before this run)")
print("=" * 112)
print(f"  VAL net edge ......... {v.net:+.2f} bp/trade      (> 0 required)")
print(f"  VAL t ................ {v.t:+.2f}                 (> 2 for PASS)")
print(f"  VAL shrunk edge ...... {v.shrunk:+.2f} bp         (>= +5 for PASS)")
print(f"  VAL n ................ {v.n:.0f} trades")
print(f"\n  VERDICT: {verdict}")
print(f"\n  TRAIN for comparison: net {R[R.period=='TRAIN'].iloc[0].net:+.2f}, "
      f"shrunk {R[R.period=='TRAIN'].iloc[0].shrunk:+.2f}, "
      f"t {R[R.period=='TRAIN'].iloc[0].t:+.2f}")
print("  TRAIN is spent data and carries no evidential weight — shown only to see whether the")
print("  engine reproduces x099 (which reported +13.12 shrunk on its own price series).")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
eq = res.equity_curve
ax[0].plot(eq.index, eq.values / 1e6, color=PAL[0], lw=1.2)
ax[0].axhline(1.0, color=GRAY, ls=":", lw=1.2)
ax[0].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[0].axvspan(VAL0, eq.index.max(), color=PAL[3], alpha=.13)
ax[0].set_ylabel("equity, $m")
ax[0].set_title(f"Engine equity, costs on — VAL (amber) is the only out-of-sample part\n"
                f"VAL: {v.n:.0f} trades, net {v.net:+.2f} bp/trade, verdict {verdict}")

xx = np.arange(2)
ax[1].bar(xx - 0.2, R.gross, width=0.4, color=PAL[0], label="gross bp/trade")
ax[1].bar(xx + 0.2, R.net, width=0.4,
          color=[PAL[0] if q > 0 else PAL[5] for q in R.net], label="net bp/trade")
ax[1].plot(xx, R.cost, "_", ms=26, color=PAL[5], label="cost")
ax[1].plot(xx, R.shrunk, "o", ms=9, color="#0b0b0b", label="shrunk (what to believe)")
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].axhline(5.0, color=PAL[3], ls="--", lw=1.4, label="pre-registered +5 bp bar")
ax[1].set_xticks(xx)
ax[1].set_xticklabels(R.period)
ax[1].set_ylabel("bp per trade")
ax[1].set_title("TRAIN is spent; VAL is the test\nthe dashed line was written before the run")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 4, "engine_run")
