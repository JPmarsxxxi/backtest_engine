# Cell 9 — Selection / Deflated Sharpe
# Stage 9 • skill: skills/09-selection.md   (MANDATORY even at K=1)
# K counts every researcher degree of freedom exercised on this dataset, per your decision.

from backtest.selection import dsr, expected_max_sr, effective_k, sidak_alpha, bonferroni_alpha

# ---------------------------------------------------------------- the trial ledger
# Honest accounting: each row is a fork where a different choice would have produced a
# different Sharpe. "run" = executed end-to-end; "offered" = I presented it and one was chosen.
LEDGER = [
    ("var_lags reading",        "k_ar_diff=1 (rank 1) | k_ar_diff=2 (rank 0, no trades)", 2, "both evaluated"),
    ("price floor",             "unfloored | floored at 0.01",                            2, "both run end-to-end"),
    ("regime rule",             "live | frozen-at-entry",                                 2, "live run, frozen planned"),
    ("forgetting half-life",    "1y | 2y | 4y",                                           3, "2y chosen of 3 offered"),
    ("entry gate scope",        "full Volterra entry | exit-only",                        2, "full chosen of 2"),
    ("cost basis",              "per-side | round-trip",                                  2, "per-side chosen of 2"),
    ("CPCV geometry",           "6/2 | 8/2 | 5/2",                                        3, "6/2 chosen of 3"),
    ("ann_factor",              "234 | 252",                                              2, "both reported"),
]
print("TRIAL LEDGER — researcher degrees of freedom exercised on this dataset")
print(f"{'fork':24s} {'options':52s} {'n':>3s}  status")
for name, opts, n, status in LEDGER:
    print(f"  {name:22s} {opts:52s} {n:>3d}  {status}")
K_ADDITIVE = len(LEDGER)
K_MULT = int(np.prod([n for _, _, n, _ in LEDGER]))
K_EXECUTED = 2                      # configurations actually run end-to-end to a Sharpe
print(f"\n  decision points (additive)                 K = {K_ADDITIVE}")
print(f"  configurations actually executed           K = {K_EXECUTED}")
print(f"  full combinatorial space of those forks    K = {K_MULT}")
print(f"  -> headline uses K = {K_ADDITIVE} (your 'count everything' choice); "
      f"the curve below shows the whole range.")

# ---------------------------------------------------------------- DSR
r = result.returns.dropna()
K_HEAD = K_ADDITIVE
d_head = float(dsr(r, K_HEAD))
print(f"\nDSR at headline K={K_HEAD}: {d_head:.4f}")
print(f"  (PSR vs 0 was {rep.psr:.4f}; DSR at K=1 reduces to it: {float(dsr(r, 1)):.4f})")

print(f"\nDSR vs K  —  P(true SR > expected luck-max across K trials)")
print(f"  {'K':>5s}  {'E[max SR] (per-bar)':>20s}  {'DSR':>7s}")
ks = [1, 2, 3, 5, 8, 16, 32, 64, 128, K_MULT]
curve = {}
sr_pb = float(r.mean() / r.std(ddof=1))
from backtest.metrics import sharpe_var_term
vt = float(sharpe_var_term(r.to_numpy(), sr_pb))
var_sr = vt / len(r)
for k in ks:
    e = float(expected_max_sr(k, var_sr))
    dv = float(dsr(r, k))
    curve[k] = dv
    print(f"  {k:5d}  {e:20.6f}  {dv:7.4f}")

# where does it cross the usual thresholds?
kk = np.arange(1, 2001)
dd = np.array([float(dsr(r, int(k))) for k in kk])
def cross(th):
    idx = np.where(dd < th)[0]
    return int(kk[idx[0]]) if len(idx) else None
k95, k50 = cross(0.95), cross(0.50)
print(f"\n  DSR falls below 0.95 at K = {k95}")
print(f"  DSR falls below 0.50 at K = {k50}")
print(f"  per-bar SR {sr_pb:.5f}; single-trial SR variance {var_sr:.3e}")

# ---------------------------------------------------------------- family-wise alphas
print(f"\nfamily-wise corrections at K={K_HEAD}: "
      f"sidak_alpha {sidak_alpha(0.05, K_HEAD):.5f}   bonferroni_alpha {bonferroni_alpha(0.05, K_HEAD):.5f}")

# ---------------------------------------------------------------- path independence
pe = pd.read_parquet("cell8_path_equity.parquet")
pr = pe.pct_change().dropna(how="all")
ek = int(effective_k(pr, threshold=0.5, method="single"))
print(f"\neffective_k on the {pr.shape[1]} CPCV PATHS = {ek}")
print("  NB this is a path-independence diagnostic, NOT a trial count: CPCV paths are")
print("  resamplings of one strategy, not separate strategies. It says the 5 paths collapse")
print(f"  to ~{ek} independent unit(s) — consistent with 4 of 5 having near-identical Sharpe.")

cell9 = {
    "ledger": [{"fork": n, "options": o, "n": k, "status": s} for n, o, k, s in LEDGER],
    "K_additive": K_ADDITIVE, "K_executed": K_EXECUTED, "K_multiplicative": K_MULT,
    "K_headline": K_HEAD, "dsr_headline": d_head, "psr_vs_0": float(rep.psr),
    "dsr_curve": {str(k): v for k, v in curve.items()},
    "dsr_below_095_at_K": k95, "dsr_below_050_at_K": k50,
    "sr_per_bar": sr_pb, "sr_variance": var_sr,
    "sidak_alpha": float(sidak_alpha(0.05, K_HEAD)),
    "bonferroni_alpha": float(bonferroni_alpha(0.05, K_HEAD)),
    "effective_k_cpcv_paths": ek,
    "effective_k_note": "path-independence diagnostic, not a trial count",
}
Path("cell9_dsr.json").write_text(json.dumps(cell9, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- plot
fig = go.Figure()
fig.add_trace(go.Scatter(x=kk, y=dd, name="DSR", line=dict(color=PAL[0], width=1.8)))
fig.add_hline(y=0.95, line=dict(color=PAL[7], width=1.2, dash="dash"))
fig.add_annotation(x=np.log10(2000), y=0.95, text="0.95 ", showarrow=False, xanchor="right",
                   yshift=9, font=dict(color=PAL[7], size=11))
fig.add_hline(y=0.50, line=dict(color=GRAY, width=1, dash="dot"))
for k, lab, col in [(K_EXECUTED, f"K={K_EXECUTED} run", PAL[4]),
                    (K_HEAD, f"K={K_HEAD} headline", PAL[3]),
                    (K_MULT, f"K={K_MULT} full space", PAL[5])]:
    fig.add_vline(x=k, line=dict(color=col, width=1.2, dash="dash"))
    fig.add_annotation(x=np.log10(k), y=1.0, yref="paper", yanchor="bottom", xanchor="left",
                       text=f" {lab}: {curve.get(k, float(dsr(r, k))):.2f}",
                       showarrow=False, font=dict(color=col, size=10))
fig.update_xaxes(type="log", title_text="K (number of trials)")
fig.update_yaxes(title_text="DSR", range=[0, 1])
fig.update_layout(
    title=f"Deflated Sharpe survives only a handful of trials: DSR drops below 0.95 at K={k95} "
          f"and below 0.50 at K={k50}",
    showlegend=False, margin=dict(t=110))
cellplot(fig, 9, "dsr_vs_k")

pd.DataFrame({"K": list(curve), "DSR": [round(v, 4) for v in curve.values()]})
