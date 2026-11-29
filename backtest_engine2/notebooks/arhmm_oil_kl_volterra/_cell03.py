# Cell 3 — Kitapbayev-Leung Volterra free boundaries (a-1701-00875 eqs. 3.11 / 3.47)
# Stage 2 (cont.) • skill: skills/02-strategy.md
# Pure numerics: solve + VALIDATE the boundaries in isolation before any engine contact.
#
# UNITS. ar_to_ou() returns (mu, sigma) in per-DAY units because the Remark 2.1 map uses
# Delta = 1 day. The spec's T=1 / r=0.01 are a-1701's ANNUAL illustration values. We work in
# days: T_days = 252 (the "T = 1yr max hold" decision), r_daily = r_annual / 252. Boundary
# LEVELS are invariant under time rescaling, so this is a change of axis, not of strategy.

import importlib

import kl_volterra
importlib.reload(kl_volterra)
from kl_volterra import (long_boundaries, short_boundaries, value_exit,      # noqa: E402
                         mc_exit_value, mc_const_threshold_value)

BARS_PER_YEAR = 252
T_DAYS = float(P["T"] * BARS_PER_YEAR)          # spec T=1 (year) -> 252 bars, per your decision
R_DAILY = float(P["r"]) / BARS_PER_YEAR         # spec r=0.01 annual -> per-day
NV = int(P["N_volterra"])                       # 500
H_GRID = T_DAYS / NV

print(f"grid: T = {T_DAYS:.0f} days ({P['T']} yr), r_daily = {R_DAILY:.3e} "
      f"(annual {P['r']}), N_volterra = {NV}, h = {H_GRID:.4f} days")

BND = {}
rows = []
for i, o in enumerate(ou):
    if o is None:
        print(f"regime {i}: no valid OU -> no boundaries (PredI-only), per decision")
        continue
    mu_i, th_i, sg_i = o
    s_i = sg_i / np.sqrt(2.0 * mu_i)                       # stationary sd
    xstar_i = mu_i * th_i / (mu_i + R_DAILY)
    eL, bL = long_boundaries(mu_i, th_i, sg_i, R_DAILY, T_DAYS, NV)
    eS, bS = short_boundaries(mu_i, th_i, sg_i, R_DAILY, T_DAYS, NV)
    BND[i] = {"mu": mu_i, "theta": th_i, "sigma": sg_i, "s": s_i, "xstar": xstar_i,
              "bE_long": eL, "bL_long": bL, "bE_short": eS, "bL_short": bS}

    hl = np.log(2.0) / mu_i
    # how far before the horizon does the boundary still move? (finite-horizon content)
    far = bL[-1]
    reach = np.argmax(bL >= far - 0.01 * (far - xstar_i)) * H_GRID if far > xstar_i else 0.0
    rows.append((i, mu_i, th_i, sg_i, hl, xstar_i, bL[-1], (bL[-1] - xstar_i) / s_i, reach))
    print(f"\nregime {i}:  mu {mu_i:.5f}/day  theta {th_i:+.4f}  sigma {sg_i:.4f}  "
          f"stat.sd {s_i:.4f}  half-life {hl:.2f} d")
    print(f"   x* = {xstar_i:+.4f}")
    print(f"   b^L(long)  tau=0 -> {bL[0]:+.4f}   tau=1d -> {bL[int(1/H_GRID)]:+.4f}   "
          f"tau=21d -> {bL[int(21/H_GRID)]:+.4f}   tau=T -> {bL[-1]:+.4f}  "
          f"({(bL[-1]-xstar_i)/s_i:+.2f} stat.sd above x*)")
    print(f"   b^E(long)  flat at {eL[0]:+.4f}?  {bool(np.allclose(eL, eL[0]))}   "
          f"(= x*: {bool(abs(eL[0]-xstar_i) < 1e-9)})")
    print(f"   b^L(short) tau=T -> {bS[-1]:+.4f}   b^E(short) flat at {eS[0]:+.4f}")
    print(f"   boundary within 1% of its tau=T value once tau >= {reach:.1f} d "
          f"= {reach/hl:.1f} half-lives  -> finite-horizon content lives in that window only")

# ---------------------------------------------------------------- validation
print("\n" + "=" * 78)
print("VALIDATION (a wrong boundary makes plausible-looking trades, so this is not optional)")
print("=" * 78)
val = {}
for i, d in BND.items():
    mu_i, th_i, sg_i, s_i, xs_i = d["mu"], d["theta"], d["sigma"], d["s"], d["xstar"]
    bL, hl_i = d["bL_long"], np.log(2.0) / d["mu"]
    c1 = abs(bL[0] - xs_i) < 1e-12
    c2 = bool(np.all(np.diff(bL) >= -1e-10))
    c3 = bool(np.all(d["bE_long"] <= xs_i + 1e-9) and np.all(bL >= xs_i - 1e-9))
    print(f"regime {i}: [1] b^L(T)=x* {c1}   [2] monotone {c2}   [3] b^E<=x*<=b^L {c3}")

    # [4a] SOLVER correctness — on a grid fine enough to resolve this regime's half-life.
    #      The spec grid (h = T/N = 0.504 d) is 1.6 half-lives for regime 0, far too coarse to
    #      validate against; a resolution failure there says nothing about the solver.
    T_f = min(T_DAYS, 20.0 * hl_i)
    h_f = T_f / NV
    _, bL_f = long_boundaries(mu_i, th_i, sg_i, R_DAILY, T_f, NV)
    v_eep = value_exit(th_i, NV, bL_f, h_f, mu_i, th_i, sg_i, R_DAILY)
    v_mc = mc_exit_value(th_i, bL_f, h_f, mu_i, th_i, sg_i, R_DAILY, 30000, 10, 20260817)
    rel = abs(v_mc - v_eep) / max(abs(v_eep), 1e-12)
    bv_f = max(mc_const_threshold_value(th_i, xs_i + k * s_i, NV, h_f, mu_i, th_i, sg_i,
                                        R_DAILY, 30000, 10, 20260817)
               for k in np.arange(0.0, 4.01, 0.2))
    c4 = (rel < 0.05) and (v_mc >= bv_f - 1e-9)
    print(f"           [4a] SOLVER (fine grid T={T_f:.1f}d, step {h_f/10/hl_i:.3f} half-lives): "
          f"V_EEP {v_eep:.4f} vs V_MC {v_mc:.4f} (rel {rel:.3f}); beats best constant "
          f"{bv_f:.4f}: {bool(v_mc >= bv_f)}  -> {c4}")

    # [4b] DAILY APPLICABILITY — the operative question. The backtest can only act on daily
    #      closes, so re-solve on a 1-day grid and monitor exactly daily.
    N_d = int(T_DAYS)
    _, bL_d = long_boundaries(mu_i, th_i, sg_i, R_DAILY, T_DAYS, N_d)
    v_bd = mc_exit_value(th_i, bL_d, 1.0, mu_i, th_i, sg_i, R_DAILY, 60000, 1, 99)
    kbest, bv_d = max(((k, mc_const_threshold_value(th_i, xs_i + k * s_i, N_d, 1.0, mu_i, th_i,
                                                    sg_i, R_DAILY, 60000, 1, 99))
                       for k in np.arange(0.0, 4.01, 0.1)), key=lambda z: z[1])
    beats_daily = bool(v_bd >= bv_d)
    print(f"           [4b] DAILY monitoring ({1.0/hl_i:.2f} half-lives per bar): "
          f"boundary {v_bd:.4f} vs best constant x*+{kbest:.1f}sd {bv_d:.4f} "
          f"-> boundary wins: {beats_daily} (edge {v_bd - bv_d:+.4f})")

    val[i] = {"terminal_ok": bool(c1), "monotone_ok": c2, "ordering_ok": c3,
              "solver_ok": bool(c4), "solver_rel_err": float(rel),
              "half_life_days": float(hl_i), "bars_per_half_life": float(1.0 / hl_i),
              "daily_boundary_value": float(v_bd), "daily_best_constant": float(bv_d),
              "daily_best_constant_sd": float(kbest),
              "boundary_beats_constant_daily": beats_daily}

SOLVER_OK = all(v["solver_ok"] and v["terminal_ok"] and v["monotone_ok"] and v["ordering_ok"]
                for v in val.values())
DAILY_OK = all(v["boundary_beats_constant_daily"] for v in val.values())
print(f"\nSOLVER CORRECT (fine grid): {SOLVER_OK}")
print(f"BOUNDARY ADDS VALUE AT DAILY MONITORING: {DAILY_OK}")
if not DAILY_OK:
    print("  -> a-1701's optimal-stopping exit provides no edge over a constant threshold once\n"
          "     zeta* is checked only on daily closes. This is the spec's own transfer_risk\n"
          "     ('continuous monitoring ... replaced by a discrete daily check'), now measured.")
ALL_OK = SOLVER_OK

cell3 = {"T_days": T_DAYS, "r_daily": R_DAILY, "N_volterra": NV, "h_days": H_GRID,
         "bars_per_year": BARS_PER_YEAR, "validation": val, "all_ok": bool(ALL_OK),
         "entry_boundary_is_constant_xstar": True,
         "entry_boundary_note": "b^E is CONSTANT at x*: the entry driver (d_t+L-r)(V-x) = -H(x) "
                                "is time-independent, so with zero entry fee the entry region is "
                                "exactly {x <= x*}. a-1701 sec.6 leaves the c>0 case unsolved.",
         "regimes": {int(i): {k: float(v) for k, v in d.items() if k in
                              ("mu", "theta", "sigma", "s", "xstar")} for i, d in BND.items()}}
for i, d in BND.items():
    cell3["regimes"][int(i)]["bL_long_at_T"] = float(d["bL_long"][-1])
    cell3["regimes"][int(i)]["bL_short_at_T"] = float(d["bL_short"][-1])
Path("cell3_meta.json").write_text(json.dumps(cell3, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- plot
tau = np.arange(NV + 1) * H_GRID
fig = make_subplots(rows=1, cols=len(BND), shared_yaxes=False,
                    subplot_titles=[f"regime {i}  (half-life {np.log(2)/BND[i]['mu']:.1f} d)"
                                    for i in BND])
for c, (i, d) in enumerate(BND.items(), start=1):
    sd_units = lambda arr: (arr - d["xstar"]) / d["s"]                      # noqa: E731
    fig.add_trace(go.Scatter(x=tau, y=sd_units(d["bL_long"]), name="b^L exit (long)",
                             line=dict(color=PAL[0], width=1.8), showlegend=(c == 1)),
                  row=1, col=c)
    fig.add_trace(go.Scatter(x=tau, y=sd_units(d["bE_long"]), name="b^E entry (long) = x*",
                             line=dict(color=PAL[3], width=1.8, dash="dash"), showlegend=(c == 1)),
                  row=1, col=c)
    # the baseline the boundary must beat, measured at DAILY monitoring
    fig.add_trace(go.Scatter(x=tau, y=np.full_like(tau, val[i]["daily_best_constant_sd"]),
                             name="best constant threshold (daily monitoring)",
                             line=dict(color=GRAY, width=1.6, dash="dot"), showlegend=(c == 1)),
                  row=1, col=c)
    fig.add_annotation(x=np.log10(tau[-1]), y=val[i]["daily_best_constant_sd"], row=1, col=c,
                       text=f"boundary loses by {val[i]['daily_boundary_value'] - val[i]['daily_best_constant']:+.2f}",
                       showarrow=False, yshift=-14, xanchor="right",
                       font=dict(color=GRAY, size=10))
    fig.update_xaxes(title_text="time to horizon T (days)", type="log", row=1, col=c)
fig.update_yaxes(title_text="boundary, stationary sd above x*", row=1, col=1)
fig.update_layout(
    title="Boundary keeps rising out to T=252d, but a constant threshold beats it once the "
          "exit is only checked daily",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=110))
cellplot(fig, 3, "volterra_boundaries")

pd.DataFrame(rows, columns=["regime", "mu", "theta", "sigma", "half_life_d", "x*",
                            "bL(T)", "bL(T) in sd", "flat_after_d"]).round(4)
