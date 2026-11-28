# Cell 2 — Spread (Johansen, weekly) + N=2 AR-HMM (filter-based EM) + Remark 2.1 OU map
# Stage 2 • skill: skills/02-strategy.md
# Estimation only. No weights, no free boundaries, no engine — those are Cell 3 / Cell 5.
# Everything here is fitted on the TRAIN sample only (dates < t_B); OOS is never touched.

import importlib

import kl_spread_arhmm
importlib.reload(kl_spread_arhmm)
from kl_spread_arhmm import JohansenSpread, ARHMM, ar_to_ou   # noqa: E402
from scipy.stats import norm                                   # noqa: E402
from plotly.subplots import make_subplots                      # noqa: E402

BANDWIDTH_ALPHA = P["bandwidth_alpha"]                  # 0.20
Q = float(norm.ppf(1.0 - BANDWIDTH_ALPHA / 2.0))        # |q_{alpha/2}| = 1.2816
NUMERAIRE = "BZ=F"                                      # spec illustration pins Brent to 1

px_train = prices.loc[prices.index < T_B]
px_oos = prices.loc[prices.index >= T_B]

# ---------------------------------------------------------------- 1. Johansen on WEEKLY
js = JohansenSpread(numeraire=NUMERAIRE, var_lags=P["var_lags"], det_order=0,
                    alpha_level=0.05).fit(px_train)

print(f"Johansen trace test  (weekly W-FRI, det_order=0, k_ar_diff={js.k_ar_diff} "
      f"[= var_lags {P['var_lags']} - 1], train {len(px_train)} daily -> "
      f"{len(px_train.resample('W-FRI').last().dropna())} weekly obs)")
for r in range(len(js.trace_stat)):
    rej = "REJECT" if js.trace_stat[r] > js.trace_cv[r] else "accept"
    print(f"  H0: rank <= {r}   trace {js.trace_stat[r]:8.3f}   cv(95%) {js.trace_cv[r]:8.3f}   {rej}")
print(f"  -> rank = {js.rank}   (spec.filters[0] requires rank == 1)")

# robustness: the spec's 'var_lags: 2' is ambiguous between VAR(2) and k_ar_diff=2
alt = JohansenSpread(numeraire=NUMERAIRE, var_lags=3, det_order=0).fit(px_train)  # k_ar_diff=2
print(f"  [robustness] k_ar_diff=2 -> rank = {alt.rank}, "
      f"lam = {dict(alt.lam.round(4))}, l0 = {alt.l0:.4f}")

RANK_OK = (js.rank == 1)
print(f"\nlambda (numeraire {NUMERAIRE} = 1):")
for a in js.assets:
    print(f"  lam[{a:24s}] = {js.lam[a]:+.4f}")
print(f"  l0 = {js.l0:+.4f}    (spec illustration: 1, -0.6982 (SC), -0.3402 (WTI), l0 +0.4322)")

S_all = js.spread(prices)
G_all = js.gross_notional(prices)
S_train, S_oos = S_all.loc[S_all.index < T_B], S_all.loc[S_all.index >= T_B]
print(f"\nS_t  train mean {S_train.mean():+.4f} sd {S_train.std():.4f} | "
      f"OOS mean {S_oos.mean():+.4f} sd {S_oos.std():.4f}")
print(f"G_t  train mean {G_all[G_all.index < T_B].mean():.2f} | OOS mean {G_all[G_all.index >= T_B].mean():.2f}")

# ---------------------------------------------------------------- 2. N=2 AR-HMM, filter EM
hmm = ARHMM(n_states=P["N"], ols_init_points=P["ols_init_points"],
            pi_11_init=P["pi_11_init"], pi_22_init=P["pi_22_init"]).fit(S_train.to_numpy())

print(f"\nAR-HMM  N={hmm.n_states}  EM iters {hmm.n_iter} converged={hmm.converged}  "
      f"loglik {hmm.loglik:.2f}")
print("  regime   gamma       alpha        eta      half-life(d)   ergodic")
erg, hl = hmm.ergodic(), hmm.half_life()
for i in range(hmm.n_states):
    print(f"    {i}    {hmm.gamma[i]:+9.4f}  {hmm.alpha[i]:+9.5f}  {hmm.eta[i]:9.4f}  "
          f"{hl[i]:12.2f}   {erg[i]:7.3f}")
print(f"  Pi = {np.round(hmm.Pi, 4).tolist()}   (init pi_11 {P['pi_11_init']}, pi_22 {P['pi_22_init']})")

# ---------------------------------------------------------------- 3. Remark 2.1 -> OU
print("\nRemark 2.1 map (Delta=1 daily): a=-ln(alpha)/D, beta=gamma/(1-alpha), xi=eta*sqrt(2a/(1-alpha^2))")
ou = hmm.ou_params(delta=1.0)
for i, o in enumerate(ou):
    if o is None:
        print(f"    regime {i}: NO VALID OU  (alpha={hmm.alpha[i]:+.5f} outside (0,1)) "
              f"-> PredI-only in this regime, per decision")
    else:
        mu, th, sg = o
        print(f"    regime {i}: mu {mu:.5f}  theta {th:+.4f}  sigma {sg:.4f}   "
              f"x* = mu*theta/(mu+r) = {mu * th / (mu + P['r']):+.4f}")
N_BAD_OU = sum(o is None for o in ou)

# ---------------------------------------------------------------- 4. PredI bands on train
xi_f, ll_chk = hmm.filter(S_train.to_numpy())
state_map = xi_f.argmax(axis=1)                     # X_hat_t, MAP of the filtered distribution
s_prev = S_train.to_numpy()[:-1]
m_hat = hmm.gamma[state_map] + hmm.alpha[state_map] * s_prev
sd_hat = hmm.eta[state_map]
lo, hi = m_hat - Q * sd_hat, m_hat + Q * sd_hat
s_now = S_train.to_numpy()[1:]
outside = (s_now < lo) | (s_now > hi)
band_idx = S_train.index[1:]

print(f"\nPredI bands (alpha={BANDWIDTH_ALPHA}, |q|={Q:.4f}) on TRAIN:")
print(f"  S_t outside the interval on {outside.sum()} / {len(outside)} bars = {outside.mean():.2%} "
      f"(nominal {BANDWIDTH_ALPHA:.0%} if the model were correctly specified)")
print(f"  of those, S_t > 0 (-> SHORT lambda): {int(((s_now > hi) & (s_now > 0)).sum() + ((s_now < lo) & (s_now > 0)).sum())}"
      f" | S_t < 0 (-> LONG lambda): {int(((s_now > hi) & (s_now < 0)).sum() + ((s_now < lo) & (s_now < 0)).sum())}")
print(f"  regime occupancy (MAP): {dict(zip(*np.unique(state_map, return_counts=True)))}")

cell2 = {
    "rank": int(js.rank), "rank_ok": bool(RANK_OK),
    "trace_stat": js.trace_stat.tolist(), "trace_cv95": js.trace_cv.tolist(),
    "k_ar_diff": js.k_ar_diff, "rank_alt_k_ar_diff_2": int(alt.rank),
    "lam": {k: float(v) for k, v in js.lam.items()}, "l0": float(js.l0),
    "hmm": {"gamma": hmm.gamma.tolist(), "alpha": hmm.alpha.tolist(), "eta": hmm.eta.tolist(),
            "Pi": hmm.Pi.tolist(), "loglik": hmm.loglik, "n_iter": hmm.n_iter,
            "converged": bool(hmm.converged), "half_life_days": hl.tolist(),
            "ergodic": erg.tolist()},
    "ou": [None if o is None else {"mu": o[0], "theta": o[1], "sigma": o[2]} for o in ou],
    "n_regimes_without_ou": int(N_BAD_OU),
    "predi": {"q": Q, "bandwidth_alpha": BANDWIDTH_ALPHA,
              "train_outside_frac": float(outside.mean()), "train_outside_n": int(outside.sum())},
}
Path("cell2_meta.json").write_text(json.dumps(cell2, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- plot
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                    vertical_spacing=0.07,
                    subplot_titles=("", "filtered P(fast-reverting regime)"))
fig.add_trace(go.Scatter(x=band_idx, y=hi, name=f"PredI band (alpha={BANDWIDTH_ALPHA})",
                         line=dict(color=GRAY, width=0.9)), row=1, col=1)
fig.add_trace(go.Scatter(x=band_idx, y=lo, name="", showlegend=False, fill="tonexty",
                         fillcolor="rgba(155,154,148,0.22)",
                         line=dict(color=GRAY, width=0.9)), row=1, col=1)
fig.add_trace(go.Scatter(x=S_train.index, y=S_train.values, name="S_t (train)",
                         line=dict(color=PAL[0], width=1.2)), row=1, col=1)
fig.add_trace(go.Scatter(x=band_idx[outside], y=s_now[outside], name="PredI open signal",
                         mode="markers", marker=dict(color=PAL[5], size=4)), row=1, col=1)
fig.add_hline(y=0.0, line=dict(color=GRAY, width=1, dash="dot"), row=1, col=1)
fig.add_trace(go.Scatter(x=S_train.index[1:], y=xi_f[:, 0], name="P(regime 0)",
                         line=dict(color=PAL[3], width=1.0), showlegend=False), row=2, col=1)
fig.update_yaxes(title_text="S_t (USD/bbl)", row=1, col=1)
fig.update_yaxes(title_text="prob", range=[0, 1], row=2, col=1)
fig.update_layout(
    title=f"Spread is stationary in-sample; PredI fires on {outside.mean():.1%} of train bars "
          f"vs {BANDWIDTH_ALPHA:.0%} nominal",
    legend=dict(orientation="h", y=1.06, yanchor="bottom", x=0))
cellplot(fig, 2, "spread_predi_regimes")

js.lam.round(4)
