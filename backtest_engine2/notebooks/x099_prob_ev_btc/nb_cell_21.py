# =================================================================================================
# x099 CELL 21 — IMPLIED ODDS.   Chen & Ankenman ch4, pp.53-54.
#
# Pot odds asks what is in the pot NOW. Implied odds asks what he will pay you AFTER you hit.
#     "The combination of immediate odds and expected value from later streets is called implied odds."
#     Same hand, same $30 call:  A folds the instant the flush lands -> $4.67
#                                A calls one bet on turn and river   -> $32.43
#     "the increased equity from implied odds allowed B to call at lower pot sizes and with less
#      equity because it increases the size of what we might call THE EFFECTIVE POT."
#
# OUR PROBLEM: every trade closes on a 12-hour timer. The one that is working and the one that is
# not get identical treatment. That is folding a made flush at the moment it comes in — we never
# collect the later streets.
#
# TWO WAYS TO COLLECT, and they cost very differently:
#   HOLD LONGER   let the winner run past H. Pays SWAP RENT every night — 8.22 bp, triple Friday,
#                 against a ~11.5 bp edge. One extra night eats three quarters of everything.
#   SCALE IN      add a second unit at H/2 when the trade is onside, exit both at H. NO extra night,
#                 so no extra swap — but it does pay a full commission + spread on the added unit.
#
# THE GATE, and everything depends on it: DOES A WINNER KEEP WINNING?
#     E[ return from H to H+k | onside at H ]   vs   the same unconditional.
#   If there is no continuation, implied odds is ABSENT here and both variants are moot. That is a
#   real answer, not a gap.
#
# PRE-COMMITTED
#   GATE PASSES   continuation > 0 with t > 2 at any k.
#   VARIANT WINS  its shrunk edge beats the base rule's, on the same trades, after real costs.
#
# KNOWN LIMITATION, stated not fixed: an extension past H overlaps the next entry slot, so the
# hold-longer variant is not directly implementable without a position-stacking rule. Measured
# anyway, because if the continuation is zero the implementability question never arises.
#
# SELECTION CARDINALITY: 4 extension horizons + 1 scale-in, x 2 rules = 10 new. Running total 1,104.
# Reuses cell 20 (bayes_filter), cell 19 (cost_dyn), cell 12 (shrink, tau), cell 10 (VAR, grid, lp,
# px), cell 1 (spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import norm

H0 = 12
RULES = {"bayes .995/.90": (0.995, 0.90), "rule B corner": (1.0, 0.50)}
EXT = [6, 12, 24, 36]


def entries_for(lam, q, H=H0):
    """Rebuild cell 20's rule and return (idx, side)."""
    x = VAR["retail_ls"]["z7"].values
    xl = pd.Series(x, index=grid).shift(1).values
    fwd = (lp.shift(-H) - lp).values * 1e4
    yhat, vv, nobs = bayes_filter(xl, fwd, H, lam)
    ok = np.isfinite(yhat) & np.isfinite(fwd) & (nobs >= 200)
    ia = np.where(ok)[0]
    ia = ia[ia % H == 0]
    c, _s, _x = cost_dyn(ia, H, "ftmo_shape")
    y, sv = yhat[ia], np.sqrt(vv[ia])
    zq = norm.ppf(q)
    side = np.where((y - c) / sv > zq, 1.0, np.where((-y - c) / sv > zq, -1.0, 0.0))
    t = side != 0
    return ia[t], side[t]


def ret(idx, a, b):
    """Signed-free log return in bp from bar idx+a to bar idx+b."""
    ia = np.minimum(idx + a, len(px) - 1)
    ib = np.minimum(idx + b, len(px) - 1)
    return (np.log(px.values[ib]) - np.log(px.values[ia])) * 1e4


# =================================================================================================
# THE GATE
# =================================================================================================
print("=" * 122)
print("THE GATE — when a trade is winning at 12h, does it keep winning?")
print("=" * 122)
GATE = {}
for name, (lam, q) in RULES.items():
    idx, sd = entries_for(lam, q)
    base = sd * ret(idx, 0, H0)
    on = base > 0
    print(f"\n  {name}   n={len(idx)}   onside at 12h: {100*on.mean():.1f}%")
    print(f"{'k (h)':>8}{'cont | ONSIDE':>16}{'t':>8}{'n':>7}{'cont | offside':>17}"
          f"{'cont uncond':>14}{'swap cost':>12}{'net of rent':>14}")
    rows = []
    for k in EXT:
        c = sd * ret(idx, H0, H0 + k)
        v_on, v_off, v_all = c[on], c[~on], c
        t_on = v_on.mean() / (v_on.std(ddof=1) / np.sqrt(len(v_on))) if len(v_on) > 2 else np.nan
        # nights crossed by the EXTENSION only
        a = np.minimum(idx + H0, len(px) - 1)
        b = np.minimum(idx + H0 + k, len(px) - 1)
        nd = np.asarray((grid[b].normalize() - grid[a].normalize()).days)
        fri = np.zeros(len(idx))
        for s in range(int(nd.max()) + 1 if len(nd) else 0):
            cr = grid[a].normalize() + pd.Timedelta(days=s + 1)
            fri += ((s < nd) & (cr.dayofweek == 5)).astype(float)
        rent = SWAP_BP * ((nd > 0).astype(float) + np.maximum(nd - 1, 0) + 2 * fri)
        rows.append({"k": k, "on": v_on.mean(), "t": t_on, "n": int(on.sum()),
                     "off": v_off.mean(), "all": v_all.mean(),
                     "rent": rent[on].mean(), "net": v_on.mean() - rent[on].mean()})
        print(f"{k:>8}{v_on.mean():>16.2f}{t_on:>8.2f}{int(on.sum()):>7}{v_off.mean():>17.2f}"
              f"{v_all.mean():>14.2f}{rent[on].mean():>12.2f}{v_on.mean()-rent[on].mean():>14.2f}")
    GATE[name] = pd.DataFrame(rows)

passed = {n: (g.t > 2).any() and (g.on > 0).any() for n, g in GATE.items()}
print(f"\n  GATE: continuation > 0 with t > 2 at any k?   "
      + "   ".join(f"{n}: {'PASS' if v else 'FAIL'}" for n, v in passed.items()))

# =================================================================================================
# VARIANT 1 — HOLD LONGER (only when onside), rent charged
# =================================================================================================
print("\n" + "=" * 122)
print("VARIANT 1 — HOLD LONGER when onside at 12h.  Extension pays swap rent.")
print("=" * 122)
print(f"{'rule':>18}{'k':>5}{'n':>7}{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
V1 = []
for name, (lam, q) in RULES.items():
    idx, sd = entries_for(lam, q)
    base_r = sd * ret(idx, 0, H0)
    on = base_r > 0
    c0, _s, _x = cost_dyn(idx, H0, "ftmo_shape")
    net0 = base_r - c0
    se0 = base_r.std(ddof=1) / np.sqrt(len(base_r))
    m0, _sd0, p0 = shrink(np.array([net0.mean()]), np.array([se0]), np.array([c0.mean()]), tau)
    print(f"{name:>18}{'base':>5}{len(idx):>7}{base_r.mean():>9.2f}{c0.mean():>8.2f}"
          f"{net0.mean():>9.2f}{net0.mean()/(net0.std(ddof=1)/np.sqrt(len(net0))):>7.2f}"
          f"{m0[0]:>9.2f}{100*p0[0]:>8.1f}%")
    for k in EXT:
        gr = np.where(on, sd * ret(idx, 0, H0 + k), base_r)
        hold = np.where(on, H0 + k, H0)
        cs, _s2, _x2 = cost_dyn(idx, H0, "ftmo_shape")           # entry-side identical
        # recompute full cost for the actual hold
        xe = np.minimum(idx + hold, len(px) - 1)
        nd = np.asarray((grid[xe].normalize() - grid[idx].normalize()).days)
        fri = np.zeros(len(idx))
        for s in range(int(nd.max()) + 1 if len(nd) else 0):
            cr = grid[idx].normalize() + pd.Timedelta(days=s + 1)
            fri += ((s < nd) & (cr.dayofweek == 5)).astype(float)
        cst = (spread_bp(px.values[idx]) * SHAPE.values[idx]
               + spread_bp(px.values[xe]) * SHAPE.values[xe] + COMM_BP
               + SWAP_BP * ((nd > 0).astype(float) + np.maximum(nd - 1, 0) + 2 * fri))
        cst = np.nan_to_num(cst, nan=float(np.nanmedian(cst)))
        net = gr - cst
        se = gr.std(ddof=1) / np.sqrt(len(gr))
        m, _sdv, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)
        V1.append({"rule": name, "k": k, "net": net.mean(), "shrunk": m[0], "p": p[0],
                   "base_shrunk": m0[0]})
        print(f"{name:>18}{k:>5}{len(idx):>7}{gr.mean():>9.2f}{cst.mean():>8.2f}{net.mean():>9.2f}"
              f"{net.mean()/(net.std(ddof=1)/np.sqrt(len(net))):>7.2f}{m[0]:>9.2f}{100*p[0]:>8.1f}%")
    print()
V1 = pd.DataFrame(V1)

# =================================================================================================
# VARIANT 2 — SCALE IN at H/2 when onside. No extra night, but a full extra round trip.
# =================================================================================================
print("=" * 122)
print("VARIANT 2 — SCALE IN at 6h when onside.  Same exit, so no extra swap; pays an extra")
print("            commission + spread on the added unit.  Reported per UNIT OF BASE RISK.")
print("=" * 122)
print(f"{'rule':>18}{'n':>7}{'added%':>9}{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}"
      f"{'shrunk':>9}{'p(>0)':>9}{'vs base':>10}")
for name, (lam, q) in RULES.items():
    idx, sd = entries_for(lam, q)
    base_r = sd * ret(idx, 0, H0)
    c0, _s, _x = cost_dyn(idx, H0, "ftmo_shape")
    net0 = (base_r - c0).mean()
    on6 = sd * ret(idx, 0, H0 // 2) > 0                      # onside at the halfway mark
    add_r = sd * ret(idx, H0 // 2, H0)
    a6 = np.minimum(idx + H0 // 2, len(px) - 1)
    xe = np.minimum(idx + H0, len(px) - 1)
    nd2 = np.asarray((grid[xe].normalize() - grid[a6].normalize()).days)
    fri2 = np.zeros(len(idx))
    for s in range(int(nd2.max()) + 1 if len(nd2) else 0):
        cr = grid[a6].normalize() + pd.Timedelta(days=s + 1)
        fri2 += ((s < nd2) & (cr.dayofweek == 5)).astype(float)
    add_c = (spread_bp(px.values[a6]) * SHAPE.values[a6]
             + spread_bp(px.values[xe]) * SHAPE.values[xe] + COMM_BP
             + SWAP_BP * ((nd2 > 0).astype(float) + np.maximum(nd2 - 1, 0) + 2 * fri2))
    add_c = np.nan_to_num(add_c, nan=float(np.nanmedian(add_c)))
    gr = base_r + np.where(on6, add_r, 0.0)
    cst = c0 + np.where(on6, add_c, 0.0)
    net = gr - cst
    se = gr.std(ddof=1) / np.sqrt(len(gr))
    m, _sdv, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cst.mean()]), tau)
    se0 = base_r.std(ddof=1) / np.sqrt(len(base_r))
    m0, _s0, _p0 = shrink(np.array([net0]), np.array([se0]), np.array([c0.mean()]), tau)
    print(f"{name:>18}{len(idx):>7}{100*on6.mean():>8.1f}%{gr.mean():>9.2f}{cst.mean():>8.2f}"
          f"{net.mean():>9.2f}{net.mean()/(net.std(ddof=1)/np.sqrt(len(net))):>7.2f}"
          f"{m[0]:>9.2f}{100*p[0]:>8.1f}%{m[0]-m0[0]:>+10.2f}")

# =================================================================================================
# VERDICT
# =================================================================================================
print("\n" + "=" * 122)
print("--- pre-committed decision rule ---")
for n, g in GATE.items():
    best = g.loc[g.t.idxmax()] if g.t.notna().any() else None
    print(f"  {n:>18}  gate {'PASS' if passed[n] else 'FAIL'}   "
          f"best continuation {best.on:+.2f} bp (t {best.t:+.2f}) at k={int(best.k)}h, "
          f"rent {best.rent:.2f} -> net of rent {best.net:+.2f}")
better = V1[V1.shrunk > V1.base_shrunk]
print(f"  hold-longer settings beating their base: {len(better)} of {len(V1)}")
verdict = ("IMPLIED ODDS PRESENT" if any(passed.values()) else
           "IMPLIED ODDS ABSENT — winners do not continue; the timer costs us nothing")
print(f"  VERDICT: {verdict}")
print("=" * 122)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

for i, (n, g) in enumerate(GATE.items()):
    ax[0].plot(g.k, g.on, marker="o", ms=5, lw=2, color=PAL[i], label=f"{n} — onside")
    ax[0].plot(g.k, g["off"], marker="s", ms=4, lw=1.4, ls="--", color=PAL[i], alpha=.6,
               label=f"{n} — offside")
    ax[0].plot(g.k, g.rent, marker="x", ms=5, lw=1.4, ls=":", color=GRAY,
               label="swap rent" if i == 0 else None)
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xlabel("hours held beyond 12h")
ax[0].set_ylabel("further return, bp")
ax[0].set_title("Do winners keep winning?\nsolid above dotted = the effective pot is real")
ax[0].legend(frameon=False, fontsize=7.5)

for i, n in enumerate(RULES):
    s = V1[V1.rule == n]
    ax[1].plot(s.k, s.shrunk, marker="o", ms=5, lw=2, color=PAL[i], label=f"{n} — held longer")
    ax[1].axhline(s.base_shrunk.iloc[0], color=PAL[i], ls="--", lw=1.4,
                  label=f"{n} — base (12h timer)")
ax[1].set_xlabel("hours held beyond 12h when onside")
ax[1].set_ylabel("shrunk edge, bp/trade")
ax[1].set_title("Is the later street worth the rent?\nabove the dashed line = yes")
ax[1].legend(frameon=False, fontsize=7.5)

fig.tight_layout()
cellplot(fig, 21, "implied_odds")
