# =================================================================================================
# x100 CELL 5 — THE BOOK'S RULE.  VAL crossing #2, pre-registered in SPLITS.md before this run.
#
# Crossing #1 tested q_in = 0.90 — a confidence bar taken from a 32-cell sweep on TRAIN, not from
# the lens. It FAILED (VAL net -6.13, t -0.44). That is a failure of OUR rule, not the book's.
#
# THE BOOK'S THRESHOLD IS INDIFFERENCE:
#   "at the thresholds between one action and the next, the player will be indifferent"      11:262
#   "at the threshold value, Y will be indifferent between jamming and folding. Hence the value of
#    these two strategic options will be equal."                                             12:92
#   -> P(edge > cost) = 0.50, i.e. trade when |E[r]| > cost.  Phi^-1(0.50) = 0.
#
# And the book argues AGAINST a high confidence bar:
#   "maximizing EV means taking advantage of all the information we have at our disposal and NOT
#    NECESSARILY WAITING FOR CONFIRMATION that the information is reliable"                  3:436
#   Its own worked example acts at 47%. We required 90%.
#
# EXACTLY ONE PARAMETER MOVES: q_in 0.90 -> 0.50. Horizon, cap, lambda, MIN_OBS, feature, stamp,
# costs, panel and engine config are byte-identical to cell 4, so the comparison isolates the
# deviation and nothing else.
#
# EVIDENTIAL STATUS, stated not buried: VAL has been seen once. This is a SECOND look and its
# evidence is weaker. What makes it defensible rather than p-hacking is that q=0.50 is fixed by the
# BOOK, not chosen from VAL results — the rule existed as x099 cell 14's rule B before VAL opened.
# After this, VAL is closed. Any further variant needs TEST.
#
# PRIOR EXPECTATION, recorded before the numbers: on TRAIN the indifference rule scored LOWER
# (x099 cell 20: 8.77 vs 11.53 shrunk) and trades far more often, so n should exceed #1's 195.
# =================================================================================================
strat_book = CrowdFadeStrategy(ASSET, q_in=0.50, q_out=0.50)     # <-- INDIFFERENCE, both sides
eng_book = Engine(panel, strat_book, costs=costs, liquidity=liquidity, initial_capital=1_000_000.0)
res_book = eng_book.run(start=panel.dates[212])

print("=" * 112)
print("THE BOOK'S RULE — indifference entry, everything else identical to cell 4")
print("=" * 112)
print(f"  {strat_book!r}")
assert float(res_book.unfilled.abs().sum().sum()) == 0.0, "unfilled trades"
print(f"  final equity ......... ${res_book.equity_curve.iloc[-1]:,.0f}   unfilled 0.00")


def round_trips(result):
    w = result.weights[ASSET].fillna(0.0)
    pnl, pos = result.pnl, result.positions[ASSET]
    cst = result.costs.sum(axis=1) if isinstance(result.costs, pd.DataFrame) else result.costs
    pxr = prices[ASSET].reindex(w.index)
    nz = (w.abs() > 1e-12).values
    out, i = [], 0
    while i < len(nz):
        if nz[i]:
            j = i
            while j + 1 < len(nz) and nz[j + 1]:
                j += 1
            notional = abs(float(pos.iloc[i]))
            if notional > 0:
                nd = float(pnl.iloc[i:j + 1].sum())
                cd = float(cst.iloc[i:j + 1].sum())
                out.append({"t": w.index[i], "side": float(np.sign(w.iloc[i])), "hold_h": j - i,
                            "net_bp": nd / notional * 1e4, "cost_bp": cd / notional * 1e4,
                            "gross_bp": (nd + cd) / notional * 1e4,
                            "fwd_bp": (np.log(pxr.iloc[j]) - np.log(pxr.iloc[i])) * 1e4})
            i = j + 1
        else:
            i += 1
    d = pd.DataFrame(out).set_index("t")
    d["period"] = np.where(d.index <= TRAIN_END, "TRAIN", np.where(d.index >= VAL0, "VAL", "?"))
    return d


TB = round_trips(res_book)
assert (TB.period != "?").all(), "a trade fell in the embargo"
RB = pd.DataFrame([report(k, TB[TB.period == k]) for k in ["TRAIN", "VAL"]])

print("\n" + "=" * 112)
print("RESULTS — book's rule (q_in=0.50), reported separately")
print("=" * 112)
print(f"{'period':>8}{'n':>7}{'hold':>7}{'%long':>7}{'gross':>9}{'cost':>8}{'net':>9}"
      f"{'t':>7}{'shrunk':>9}{'p(>0)':>9}{'BETA':>9}{'SIGNAL':>9}")
for _, r in RB.iterrows():
    print(f"{r.period:>8}{r.n:>7.0f}{r.hold_h:>7.0f}{r.pct_long:>6.0f}%{r.gross:>9.2f}"
          f"{r.cost:>8.2f}{r.net:>9.2f}{r.t:>7.2f}{r.shrunk:>9.2f}{100*r.p_pos:>8.1f}%"
          f"{r.beta:>9.2f}{r.signal:>9.2f}")

print("\n" + "=" * 112)
print("HEAD TO HEAD ON VAL — the only thing that differs is the entry threshold")
print("=" * 112)
v1 = R[R.period == "VAL"].iloc[0]
v2 = RB[RB.period == "VAL"].iloc[0]
print(f"{'':>26}{'#1  q_in=0.90 (ours)':>24}{'#2  q_in=0.50 (book)':>24}")
for lbl, k in [("trades", "n"), ("median hold, h", "hold_h"), ("% long", "pct_long"),
               ("gross bp", "gross"), ("cost bp", "cost"), ("net bp", "net"),
               ("t", "t"), ("shrunk bp", "shrunk"), ("BETA bp", "beta"), ("SIGNAL bp", "signal")]:
    print(f"{lbl:>26}{v1[k]:>24.2f}{v2[k]:>24.2f}")

verdict2 = ("FAIL" if v2.net <= 0 else
            "PASS" if (v2.t > 2 and v2.shrunk >= 5.0) else "PARTIAL")
print("\n" + "=" * 112)
print("PRE-REGISTERED VERDICT — crossing #2 (SPLITS.md, written before this run)")
print("=" * 112)
print(f"  VAL net edge ......... {v2.net:+.2f} bp/trade      (> 0 required)")
print(f"  VAL t ................ {v2.t:+.2f}                 (> 2 for PASS)")
print(f"  VAL shrunk edge ...... {v2.shrunk:+.2f} bp         (>= +5 for PASS)")
print(f"  VAL n ................ {v2.n:.0f} trades          (#1 had {v1.n:.0f})")
print(f"\n  VERDICT: {verdict2}")
print(f"\n  crossing #1 (our tuned rule) was FAIL at {v1.net:+.2f} bp.")
print(f"  Same bar, unrelaxed. VAL is now closed — any further variant needs TEST.")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
for r_, lbl, col in [(res, "#1  q_in=0.90 (ours)", GRAY), (res_book, "#2  q_in=0.50 (book)", PAL[0])]:
    e = r_.equity_curve
    ax[0].plot(e.index, e.values / 1e6, color=col, lw=1.3, label=lbl)
ax[0].axhline(1.0, color="#0b0b0b", ls=":", lw=1.0)
ax[0].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[0].axvspan(VAL0, res.equity_curve.index.max(), color=PAL[3], alpha=.13)
ax[0].set_ylabel("equity, $m")
ax[0].set_title("Our threshold vs the book's — amber is VAL, the only out-of-sample part")
ax[0].legend(frameon=False, fontsize=9)

lbls = ["gross", "cost", "net", "shrunk"]
x1 = np.arange(len(lbls))
ax[1].bar(x1 - 0.2, [v1.gross, v1.cost, v1.net, v1.shrunk], width=0.4, color=GRAY,
          label=f"#1 q_in=0.90  (n={v1.n:.0f})")
ax[1].bar(x1 + 0.2, [v2.gross, v2.cost, v2.net, v2.shrunk], width=0.4, color=PAL[0],
          label=f"#2 q_in=0.50  (n={v2.n:.0f})")
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].axhline(5.0, color=PAL[3], ls="--", lw=1.4, label="pre-registered +5 bp bar")
ax[1].set_xticks(x1)
ax[1].set_xticklabels(lbls)
ax[1].set_ylabel("bp per trade, VAL only")
ax[1].set_title(f"VAL head to head — book's rule: {verdict2}")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 5, "book_rule_val")
