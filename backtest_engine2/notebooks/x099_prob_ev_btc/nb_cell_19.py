# =================================================================================================
# x099 CELL 19 — COSTS THAT MOVE.  Point-in-time spread, triple-Friday swap, and a spread gate.
#
# Everything from cell 14 on charged a FLAT $1.00 spread. The user caught it, and the data agrees:
# `btc_hist_halfspread_hourly.parquet` (loaded as a FEATURE in cell 9, never used as a COST) shows
# the round-trip spread rising monotonically with volatility —
#     vol Q1 0.126 bp -> Q3 0.233 -> Q5 0.604 bp,   p99/median = 6.6x
# and our signal fires hardest when positioning is extreme, i.e. when vol is high, i.e. in the
# expensive column. Charging the typical spread is adverse selection we were not paying for.
# `spread-cost-playbook` already lists "always spread-gate" as a standing rule; #029e was this exact
# catch. This is a repeat, not a new discovery.
#
# WHAT WAS ALREADY CORRECT, so it is left alone:
#   commission 0.0325%/side  -> 6.50 bp round trip. A % of notional IS flat in bp. Contract term.
#   swap -30%/yr             -> 8.22 bp/night. Same. EXCEPT the triple below.
#   spread_bp(price)         -> $1.00 fixed in DOLLARS is already a moving bp cost. Kept.
#
# THREE FIXES
#   1 POINT-IN-TIME SPREAD.  We have no FTMO spread on TRAIN (that feed starts 2025-08), so we keep
#     FTMO's measured LEVEL and borrow Binance's SHAPE:
#         spread_t = spread_bp(price_t) * (binance_spread_t / median(binance_spread))
#     i.e. the desk widens when the market widens, anchored to the $1.00 we measured. STATED AS AN
#     ASSUMPTION. The pure-Binance version is also run as an upper bound.
#   2 TRIPLE-FRIDAY SWAP.  FTMO crypto has swap_rollover3days=5: the Friday rollover is charged 3x.
#     Approximated at UTC midnight; FTMO rolls at server midnight (UTC+2/+3), so a trade straddling
#     21:00-00:00 UTC may be mis-assigned. Flagged, not fixed — we have no server clock on TRAIN.
#   3 SPREAD GATE.  Skip the trade when the spread at that bar exceeds a cap. In #029e a
#     point-in-time gate FLIPPED an all-28 FX pool from -85 Sh to positive. It can raise net edge by
#     declining the expensive bars — which is also exactly what ch12's eq 12.3 says to do when the
#     terms are bad.
#
# SELECTION CARDINALITY: the gate cap is new — 4 caps x 12 rules = 48. Running total 1,062.
#
# Reuses cell 15 (sides_and_idx), cell 14 (MIN_FIT, walkforward_fit), cell 12 (shrink, tau),
# cell 10 (VAR, grid, lp, px), cell 1 (DATA, spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY).
# TRAIN only.
# =================================================================================================
import os as _os

# --- the point-in-time spread series -----------------------------------------------------------------
_h = pd.read_parquet(_os.path.join(DATA, "btc_hist_halfspread_hourly.parquet"))
BIN_RT = (_h["half_bp"] * 2).reindex(grid)                    # Binance round-trip spread, bp
BIN_MED = float(BIN_RT.median())
SHAPE = (BIN_RT / BIN_MED).clip(lower=0.2, upper=12.0)        # multiplier on FTMO's level
SHAPE = SHAPE.ffill().fillna(1.0)                             # pre-2017-08-20 gap -> neutral

print("=" * 118)
print("THE SPREAD SERIES WE SHOULD HAVE BEEN CHARGING")
print("=" * 118)
print(f"  Binance round-trip spread on TRAIN : median {BIN_MED:.3f} bp   "
      f"p95 {BIN_RT.quantile(.95):.3f}   p99 {BIN_RT.quantile(.99):.3f}   max {BIN_RT.max():.3f}")
print(f"  coverage ........................... {BIN_RT.notna().mean():.1%} of TRAIN bars")
print(f"  multiplier SHAPE ................... median {SHAPE.median():.2f}  p95 {SHAPE.quantile(.95):.2f}"
      f"  p99 {SHAPE.quantile(.99):.2f}  (clipped to [0.2, 12])")
print("  ASSUMPTION: FTMO's level x Binance's shape. We have no FTMO spread on TRAIN.")


def cost_dyn(idx, H, mode="ftmo_shape", gate_cap=None):
    """Round-trip cost in bp per trade, and the spread actually charged at entry.

    mode 'flat'        cells 14-16 behaviour: FTMO $1.00, no widening.
         'ftmo_shape'  FTMO level x Binance shape (the honest middle).
         'binance'     the raw Binance spread (upper bound).
    Triple swap on a Friday rollover. Returns (cost_bp, entry_spread_bp, exit_index).
    """
    xe = np.minimum(idx + H, len(px) - 1)
    base_in = spread_bp(px.values[idx]) * 2.0                 # both legs at entry price scale
    base_out = spread_bp(px.values[xe]) * 2.0
    if mode == "flat":
        sp_in, sp_out = base_in / 2.0, base_out / 2.0
    elif mode == "binance":
        sp_in = BIN_RT.values[idx] / 2.0
        sp_out = BIN_RT.values[xe] / 2.0
    else:
        sp_in = (base_in / 2.0) * SHAPE.values[idx]
        sp_out = (base_out / 2.0) * SHAPE.values[xe]
    sp_in = np.nan_to_num(sp_in, nan=float(np.nanmedian(sp_in)))
    sp_out = np.nan_to_num(sp_out, nan=float(np.nanmedian(sp_out)))

    d_in, d_out = grid[idx].normalize(), grid[xe].normalize()
    nd = np.asarray((d_out - d_in).days)
    n_roll = (nd > 0).astype(float) + np.maximum(nd - 1, 0)
    # which rollovers land on a Friday->Saturday boundary? charge 3x for those
    fri = np.zeros(len(idx))
    for a in range(int(nd.max()) + 1 if len(nd) else 0):
        crossed = d_in + pd.Timedelta(days=a + 1)
        fri += ((a < nd) & (crossed.dayofweek == 5)).astype(float)   # 5 = Saturday, i.e. Friday roll
    swap = SWAP_BP * (n_roll + 2.0 * fri)
    return sp_in + sp_out + COMM_BP + swap, (sp_in + sp_out), xe


def score(window, H, rule, mode, gate_cap=None):
    idx, sd, fwd, n_ch = sides_and_idx(window, H, rule)
    if len(idx) < 40:
        return None
    cst, spr, xe = cost_dyn(idx, H, mode)
    keep = np.ones(len(idx), dtype=bool) if gate_cap is None else (spr <= gate_cap)
    if keep.sum() < 40:
        return None
    idx, sd, cst, spr = idx[keep], sd[keep], cst[keep], spr[keep]
    gr = sd * fwd[idx]
    net = gr - cst
    se = gr.std(ddof=1) / np.sqrt(len(gr))
    mu, sdv, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)
    return {"n": len(idx), "kept": 100 * keep.mean(), "spread": spr.mean(), "cost": cst.mean(),
            "gross": gr.mean(), "net": net.mean(),
            "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "shrunk": mu[0], "p_pos": p[0]}


CELLS = [(w, H, r) for w in ["z7"] for H in [6, 12] for r in ["A", "B", "C"]]

# =================================================================================================
# 1 — WHAT THE OLD MODEL WAS MISSING
# =================================================================================================
print("\n" + "=" * 118)
print("1 — FLAT vs POINT-IN-TIME.  Same trades, same signal; only the bill changes.")
print("=" * 118)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'mode':>13}{'n':>7}{'spread':>9}{'cost':>8}"
      f"{'gross':>9}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
rows = []
for (w, H, r) in CELLS:
    for mode in ["flat", "ftmo_shape", "binance"]:
        s = score(w, H, r, mode)
        if s is None:
            continue
        rows.append({"window": w, "H": H, "rule": r, "mode": mode, "gate": None, **s})
        print(f"{w:>5}{H:>4}{r:>6}{mode:>13}{s['n']:>7}{s['spread']:>9.3f}{s['cost']:>8.2f}"
              f"{s['gross']:>9.2f}{s['net']:>9.2f}{s['net_t']:>7.2f}{s['shrunk']:>9.2f}"
              f"{100*s['p_pos']:>8.1f}%")
    print()
R19 = pd.DataFrame(rows)

fl = R19[R19["mode"] == "flat"].set_index(["window", "H", "rule"])
fs = R19[R19["mode"] == "ftmo_shape"].set_index(["window", "H", "rule"])
print(f"  average cost understatement, flat vs point-in-time : "
      f"{(fs.cost - fl.cost).mean():+.2f} bp per trade")
print(f"  average shrunk-edge change ........................ "
      f"{(fs.shrunk - fl.shrunk).mean():+.2f} bp")
print(f"  (spread is only ~0.2-0.6 bp of a ~15 bp bill, so most of the change is TRIPLE-FRIDAY SWAP)")

# =================================================================================================
# 2 — THE SPREAD GATE
# =================================================================================================
print("\n" + "=" * 118)
print("2 — SPREAD GATE.  Decline the bar when the spread is above a cap (#029e; ch12 eq 12.3).")
print("=" * 118)
caps = [None, 0.60, 0.40, 0.30, 0.20]
print(f"{'win':>5}{'H':>4}{'rule':>6}{'cap bp':>9}{'kept%':>8}{'n':>7}{'spread':>9}{'cost':>8}"
      f"{'gross':>9}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
grows = []
for (w, H, r) in CELLS:
    for cap in caps:
        s = score(w, H, r, "ftmo_shape", gate_cap=cap)
        if s is None:
            print(f"{w:>5}{H:>4}{r:>6}{str(cap):>9}{'too few trades':>40}")
            continue
        grows.append({"window": w, "H": H, "rule": r, "cap": cap, **s})
        print(f"{w:>5}{H:>4}{r:>6}{('none' if cap is None else f'{cap:.2f}'):>9}{s['kept']:>7.1f}%"
              f"{s['n']:>7}{s['spread']:>9.3f}{s['cost']:>8.2f}{s['gross']:>9.2f}{s['net']:>9.2f}"
              f"{s['net_t']:>7.2f}{s['shrunk']:>9.2f}{100*s['p_pos']:>8.1f}%")
    print()
G19 = pd.DataFrame(grows)

# =================================================================================================
# 3 — VERDICT
# =================================================================================================
base = G19[G19.cap.isna()].set_index(["window", "H", "rule"])
gated = G19[G19.cap.notna()]
best_g = gated.loc[gated.groupby(["window", "H", "rule"]).shrunk.idxmax()]
helped = 0
for _, r in best_g.iterrows():
    if r.shrunk > base.loc[(r.window, r.H, r.rule)].shrunk:
        helped += 1
print("=" * 118)
print("--- verdict ---")
print(f"  cost understated by the flat model ....... {(fs.cost - fl.cost).mean():+.2f} bp/trade")
print(f"  cells where the GATE improved the edge ... {helped} of {len(best_g)}")
print(best_g[["window", "H", "rule", "cap", "kept", "n", "cost", "net", "net_t",
              "shrunk", "p_pos"]].round(3).to_string(index=False))
surv = G19[(G19.p_pos > 0.90)]
print(f"\n  cells still at p(>0) > 90% under honest costs : {len(surv)} of {len(G19)}")
if len(surv):
    b = surv.loc[surv.shrunk.idxmax()]
    print(f"  best: {b.window} {b.H}h rule {b.rule}, gate {b.cap} -> shrunk {b.shrunk:+.2f} bp, "
          f"p {100*b.p_pos:.1f}%, n {b.n}")
print(f"  VERDICT: {'SURVIVES HONEST COSTS' if len(surv) else 'DIES ON HONEST COSTS'}")
print("=" * 118)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

lab = [f"{r.window} {r.H}h\n{r.rule}" for _, r in fl.reset_index().iterrows()]
xx = np.arange(len(lab))
for i, (mode, col, nm) in enumerate([("flat", GRAY, "flat $1.00 (old)"),
                                     ("ftmo_shape", PAL[0], "point-in-time + Friday"),
                                     ("binance", PAL[2], "raw Binance (upper bound)")]):
    v = R19[R19["mode"] == mode].shrunk.values
    ax[0].bar(xx + (i - 1) * 0.26, v, width=0.26, color=col, label=nm)
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx)
ax[0].set_xticklabels(lab, fontsize=7)
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("What honest costs take off the top")
ax[0].legend(frameon=False, fontsize=8)

for i, (w, H, r) in enumerate(CELLS):
    g = G19[(G19.window == w) & (G19.H == H) & (G19.rule == r)].copy()
    g["capv"] = g.cap.fillna(99)
    g = g.sort_values("capv")
    ax[1].plot(g.capv, g.shrunk, marker="o", ms=4, lw=1.6, color=PAL[i % len(PAL)],
               label=f"{w} {H}h {r}")
ax[1].set_xscale("log")
ax[1].set_xlabel("spread gate cap, bp  (99 = no gate)")
ax[1].set_ylabel("shrunk edge, bp/trade")
ax[1].set_title("Does declining the expensive bars pay?\n#029e says it can flip a book")
ax[1].legend(frameon=False, fontsize=7.5, ncol=2)

fig.tight_layout()
cellplot(fig, 19, "dynamic_costs")
