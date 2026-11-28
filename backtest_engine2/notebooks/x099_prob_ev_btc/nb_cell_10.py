# =================================================================================================
# x099 CELL 10 — THE THREE GATES on the opponent features.
#
# Cell 9 found that three "who is on the other side" features rank forward DIRECTION, all with the
# same sign (crowd leans long -> price falls): retail_ls 13 cells |t|>3 (13/13 same sign),
# taker_ls 6 (6/6), funding 2 (2/2). toptrader_ls and open_interest were silent.
#
# Three ways that can be fake. Each gate rules one out. ORDER MATTERS — if gate 1 fails the other
# two are measuring a ghost.
#
#   GATE 1  LAG      did we actually know it at the time? Binance may stamp these later than we can
#                    read them. Shift the feature 0/1/2/4 hours and re-measure. A real effect decays
#                    gently; a timestamp artifact dies instantly.
#                    PASS: at lag 1h, |IC| >= 50% of lag 0 AND same sign.
#
#   GATE 2  YEAR     is one lucky year wearing a disguise? Cell 4 caught exactly this — a top decile
#                    that was 100% from 2021. Score each calendar year separately.
#                    PASS: sign agrees with the pooled sign in >= 75% of years with n >= 60.
#
#   GATE 3  COST     does it clear the bill? ~9 bp a round trip against an estimated single-digit
#                    gross. Trade it and charge cell 1's real cost model.
#                    PASS: net bp/trade > 0 with t > 2, measured AT LAG 1 (realistic execution).
#
# CONTROLS, not signals — these should stay silent if the mechanism is "weak players get run over":
#   toptrader_ls        top traders weighted by POSITION SIZE     (cell 9: 0 cells |t|>3)
#   toptrader_count_ls  top traders by COUNT — same units as retail, different population.
#                       I omitted this from cell 9. It is the cleanest placebo we have.
#
# NO LOOK-AHEAD: feature at t (then lagged), quintile thresholds from a TRAILING 90d window ending
# strictly before t, entries spaced one horizon apart so trades never overlap.
#
# SELECTION CARDINALITY: 5 features x 3 windows x 3 horizons = 45 combos (x4 lags for gate 1 only).
# Appended to TRIALS.md. Anything that survives still has to go through cell 8's shrinkage.
#
# TRAIN ONLY. Reuses cell 1 (DATA, SPLITS, spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY) and
# cell 9 (F, grid, m, variants, TR0, TR1).
# =================================================================================================
from scipy.stats import spearmanr

# toptrader by COUNT — the control cell 9 should have had
F["toptrader_count_ls"] = m["count_toptrader_long_short_ratio"].resample("1h").last().reindex(grid)

OPP = ["retail_ls", "taker_ls", "funding", "toptrader_ls", "toptrader_count_ls"]
ROLE = {"retail_ls": "signal", "taker_ls": "signal", "funding": "signal",
        "toptrader_ls": "CONTROL", "toptrader_count_ls": "CONTROL"}
WINS = ["lvl", "z7", "d1"]
HRS = [6, 12, 24]
LAGS = [0, 1, 2, 4]

px = F["price"]
lp = np.log(px)
VAR = {c: variants(F[c]) for c in OPP}


def ic_at(x, H, lag, mask=None):
    """Spearman IC of x (lagged) vs the forward H-hour return, on NON-OVERLAPPING samples."""
    xv = pd.Series(x, index=grid).shift(lag).values
    fwd = (lp.shift(-H) - lp).values * 1e4
    ok = np.isfinite(xv) & np.isfinite(fwd)
    if mask is not None:
        ok &= mask
    idx = np.where(ok)[0][::H]
    if len(idx) < 60:
        return np.nan, np.nan, 0
    ic = spearmanr(xv[idx], fwd[idx]).statistic
    if not np.isfinite(ic):
        return np.nan, np.nan, len(idx)
    t = ic * np.sqrt(len(idx) - 2) / np.sqrt(max(1 - ic ** 2, 1e-12))
    return ic, t, len(idx)


# =================================================================================================
# GATE 1 — LAG
# =================================================================================================
print("=" * 118)
print("GATE 1 — LAG.  Did we know it at the time?   PASS: |IC| at lag 1h >= 50% of lag 0, same sign.")
print("=" * 118)
print(f"{'feature':>20}{'role':>10}{'window':>8}{'H':>5}"
      + "".join(f"{'IC lag'+str(l):>12}" for l in LAGS) + f"{'retained':>11}{'gate1':>8}")
g1 = []
for c in OPP:
    for w in WINS:
        for H in HRS:
            ics = [ic_at(VAR[c][w].values, H, l)[0] for l in LAGS]
            i0, i1 = ics[0], ics[1]
            keep = (abs(i1) / abs(i0)) if (np.isfinite(i0) and np.isfinite(i1) and i0 != 0) else np.nan
            ok = bool(np.isfinite(keep) and keep >= 0.50 and np.sign(i0) == np.sign(i1))
            g1.append({"feature": c, "window": w, "H": H, "ic0": i0, "ic1": i1,
                       "retained": keep, "gate1": ok})
            print(f"{c:>20}{ROLE[c]:>10}{w:>8}{H:>5}"
                  + "".join(f"{v:>12.4f}" if np.isfinite(v) else f"{'-':>12}" for v in ics)
                  + f"{keep:>10.0%}" + f"{'PASS' if ok else 'fail':>8}")
G1 = pd.DataFrame(g1)
surv1_sig = G1[G1.gate1 & (G1.feature.map(ROLE) == "signal")]
surv1 = G1[G1.gate1]        # controls carried through too — they passed, so they must be compared
print(f"\n  survivors (signals only): {len(surv1_sig)} of {len(G1[G1.feature.map(ROLE)=='signal'])}")
print(f"  controls that passed (should be few): "
      f"{G1[G1.gate1 & (G1.feature.map(ROLE)=='CONTROL')].shape[0]} of "
      f"{G1[G1.feature.map(ROLE)=='CONTROL'].shape[0]}")

# =================================================================================================
# GATE 2 — YEAR
# =================================================================================================
print("\n" + "=" * 118)
print("GATE 2 — YEAR.  One lucky year?   PASS: pooled sign holds in >=75% of years with n>=60."
      "   (measured at LAG 1)")
print("=" * 118)
yrs = sorted(pd.Series(grid.year).unique())
print(f"{'feature':>20}{'role':>10}{'window':>8}{'H':>5}{'pooled IC':>12}"
      + "".join(f"{y:>10}" for y in yrs) + f"{'agree':>9}{'gate2':>8}")
g2 = []
for _, r in surv1.iterrows():
    x = VAR[r.feature][r.window].values
    pooled = r.ic1
    per, agree, tot = [], 0, 0
    for y in yrs:
        mk = np.asarray(grid.year == y)
        ic, t, n = ic_at(x, r.H, 1, mask=mk)
        per.append(ic if n >= 60 else np.nan)
        if n >= 60 and np.isfinite(ic):
            tot += 1
            agree += int(np.sign(ic) == np.sign(pooled))
    frac = agree / tot if tot else np.nan
    ok = bool(np.isfinite(frac) and frac >= 0.75 and tot >= 2)
    g2.append({**r.to_dict(), "yr_agree": frac, "yr_n": tot, "gate2": ok})
    print(f"{r.feature:>20}{ROLE[r.feature]:>10}{r.window:>8}{r.H:>5}{pooled:>12.4f}"
          + "".join(f"{v:>10.3f}" if np.isfinite(v) else f"{'-':>10}" for v in per)
          + f"{agree}/{tot:<7}" + f"{'PASS' if ok else 'fail':>8}")
G2 = pd.DataFrame(g2)
surv2 = G2[G2.gate2] if len(G2) else G2
print(f"\n  survivors: {len(surv2)} of {len(G2)}")

# =================================================================================================
# GATE 3 — COST
# =================================================================================================
print("\n" + "=" * 118)
print("GATE 3 — COST.  Trade it at LAG 1, charge cell 1's real model.   PASS: net > 0 and t > 2.")
print("=" * 118)


def trade(x, H, lag=1, q=0.20):
    """Short the top quintile of the feature, long the bottom. Thresholds from a TRAILING 90d
    window ending before t. Entries spaced H hours apart, so no trade overlaps another."""
    s = pd.Series(x, index=grid).shift(lag)
    w = 90 * 24
    hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(1 - q)
    lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(q)
    side = np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))       # fade the crowd
    fwd = (lp.shift(-H) - lp).values * 1e4
    ok = np.isfinite(s.values) & np.isfinite(hi.values) & np.isfinite(lo.values) & np.isfinite(fwd)
    idx = np.where(ok)[0][::H]
    idx = idx[side[idx] != 0]
    if len(idx) < 40:
        return None
    pe = px.values[idx]
    xe = np.minimum(idx + H, len(px) - 1)
    px_out = px.values[xe]
    roll = (grid[xe].normalize().values != grid[idx].normalize().values).astype(float) \
        + np.maximum((grid[xe].normalize() - grid[idx].normalize()).days.values - 1, 0)
    cst = spread_bp(pe) + spread_bp(px_out) + COMM_BP + SWAP_BP * roll
    gross = side[idx] * fwd[idx]
    net = gross - cst
    return {"n": len(idx), "gross": gross.mean(), "cost": cst.mean(), "net": net.mean(),
            "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "gross_t": gross.mean() / (gross.std(ddof=1) / np.sqrt(len(gross))),
            "hit_%": 100 * (net > 0).mean(), "series": (idx, net)}


print(f"{'feature':>20}{'role':>10}{'window':>8}{'H':>5}{'n':>7}{'gross':>9}{'g_t':>7}"
      f"{'cost':>8}{'net':>9}{'net_t':>8}{'hit%':>8}{'gate3':>8}")
g3, curves = [], {}
for _, r in (surv2 if len(surv2) else G2).iterrows():
    res = trade(VAR[r.feature][r.window].values, r.H)
    if res is None:
        print(f"{r.feature:>20}{ROLE[r.feature]:>10}{r.window:>8}{r.H:>5}{'too few trades':>50}")
        continue
    ok = bool(res["net"] > 0 and res["net_t"] > 2)
    curves[(r.feature, r.window, r.H)] = res.pop("series")
    g3.append({**r.to_dict(), **res, "gate3": ok})
    print(f"{r.feature:>20}{ROLE[r.feature]:>10}{r.window:>8}{r.H:>5}{res['n']:>7}{res['gross']:>9.2f}{res['gross_t']:>7.2f}"
          f"{res['cost']:>8.2f}{res['net']:>9.2f}{res['net_t']:>8.2f}{res['hit_%']:>8.1f}"
          f"{'PASS' if ok else 'fail':>8}")
G3 = pd.DataFrame(g3)

# =================================================================================================
# VERDICT
# =================================================================================================
n_sig = len(G1[G1.feature.map(ROLE) == "signal"])
win = G3[G3.gate3 & (G3.feature.map(ROLE) == "signal")] if len(G3) else G3
win_ctrl = G3[G3.gate3 & (G3.feature.map(ROLE) == "CONTROL")] if len(G3) else G3
print("\n" + "=" * 118)
print("--- pre-committed decision rule ---")
print(f"  started with ...................... {n_sig} signal combos (45 total incl. controls)")
print(f"  GATE 1 lag  survivors ............. {len(surv1)}")
print(f"  GATE 2 year survivors ............. {len(surv2)}")
print(f"  GATE 3 cost survivors ............. {len(win)}")
if len(win):
    print(win[["feature", "window", "H", "n", "gross", "cost", "net", "net_t"]].round(2).to_string(index=False))
ctrl_leak = G1[G1.gate1 & (G1.feature.map(ROLE) == "CONTROL")]
print(f"  controls through gate 1 ........... {len(ctrl_leak)} of 18 "
      f"({'clean' if len(ctrl_leak) <= 3 else 'WARNING — PLACEBO IS FIRING, mechanism story is wrong'})")
print(f"  controls clearing GATE 3 .......... {len(win_ctrl)}   (if >0, this is not a retail-vs-sharp effect)")
verdict = "SURVIVES ALL THREE GATES" if len(win) else "DEAD"
print(f"  VERDICT: {verdict}")
if len(win):
    print("  NOT a green light — every survivor still owes cell 8's shrinkage.")
print("=" * 118)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

for i, c in enumerate(OPP):
    sub = G1[G1.feature == c]
    if not len(sub):
        continue
    b = sub.loc[sub.ic0.abs().idxmax()]
    ics = [ic_at(VAR[c][b.window].values, b.H, l)[0] for l in LAGS]
    ax[0].plot(LAGS, np.abs(ics), marker="o", ms=5, lw=2 if ROLE[c] == "signal" else 1.2,
               ls="-" if ROLE[c] == "signal" else "--",
               color=PAL[i % len(PAL)] if ROLE[c] == "signal" else GRAY,
               label=f"{c} ({b.window}, {b.H}h){'' if ROLE[c]=='signal' else '  [control]'}")
ax[0].set_xticks(LAGS)
ax[0].set_xlabel("lag applied, hours")
ax[0].set_ylabel("|IC|")
ax[0].set_title("GATE 1 — does it survive not knowing it instantly?\ncliff at lag 1 = timestamp artifact")
ax[0].legend(frameon=False, fontsize=8)

if len(G3):
    lab = [f"{r.feature}\n{r.window} {r.H}h" for _, r in G3.iterrows()]
    xx = np.arange(len(G3))
    ax[1].bar(xx - .2, G3.gross, width=.4, color=PAL[0], label="gross bp/trade")
    ax[1].bar(xx + .2, G3.net, width=.4, color=[PAL[0] if v > 0 else PAL[5] for v in G3.net],
              label="net bp/trade")
    ax[1].axhline(0, color="#0b0b0b", lw=1.0)
    ax[1].set_xticks(xx)
    ax[1].set_xticklabels(lab, fontsize=7)
    ax[1].set_ylabel("bp per trade")
    ax[1].set_title(f"GATE 3 — what the bill leaves\n{len(win)} of {len(G3)} clear net>0 with t>2")
    ax[1].legend(frameon=False, fontsize=9)
else:
    ax[1].text(.5, .5, "nothing reached gate 3", ha="center", va="center", color=GRAY)
    ax[1].set_title("GATE 3 — no survivors to charge")

fig.tight_layout()
cellplot(fig, 10, "three_gates")
