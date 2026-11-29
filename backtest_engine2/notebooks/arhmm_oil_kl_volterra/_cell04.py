# Cell 4 — Strategy class + dry run (no engine, no costs yet)
# Stage 2 (cont.) • skill: skills/02-strategy.md
# Defines and instantiates the Strategy, fits it on the TRAIN window, then walks the OOS dates
# calling generate_weights directly so the entry/exit state machine can be validated BEFORE any
# money is involved. This is a diagnostic, not an engine run — PROTOCOL section 6 (costs
# mandatory) applies to Engine.run(), which is Cell 6, after the cost cell.

import time
import importlib

import kl_spread_arhmm, kl_volterra, kl_strategy
for _m in (kl_spread_arhmm, kl_volterra, kl_strategy):
    importlib.reload(_m)
from kl_strategy import KLVolterraOilStrategy, FLAT, LONG, SHORT     # noqa: E402

DECAY = 0.99863          # exponential forgetting, 504-bar (2y) half-life — your decision
REGIME_RULE = "live"     # arm A-live; the frozen arm is a separate trial

strat = KLVolterraOilStrategy(
    t_B=T_B, numeraire=NUMERAIRE, var_lags=P["var_lags"], bandwidth_alpha=P["bandwidth_alpha"],
    m=P["m"], n_states=P["N"], ols_init_points=P["ols_init_points"],
    pi_11_init=P["pi_11_init"], pi_22_init=P["pi_22_init"], decay=DECAY,
    T_years=P["T"], r_annual=P["r"], n_volterra=P["N_volterra"],
    bars_per_year=BARS_PER_YEAR, regime_rule=REGIME_RULE, use_ou_exit=True)

print(strat)
rb = strat.rebalance_dates(panel.dates)
print(f"\nrebalance dates {len(rb)} / {len(panel.dates)} bars -> "
      f"{len(rb) / (len(panel.dates) / 252):.1f} per year (daily = ~252)")
print(f"required_data {list(strat.required_data())}   risk {strat.risk}")

# ---------------------------------------------------------------- fit on TRAIN only
train_dates = panel.dates[panel.dates < T_B]
oos_dates = panel.dates[panel.dates >= T_B]
t0 = time.time()
strat.fit(panel.as_of(train_dates[-1]))
print(f"\nfit on {len(train_dates)} train bars in {time.time() - t0:.1f}s   "
      f"rank {strat.js.rank}   alpha {np.round(strat.hmm.alpha, 4).tolist()}   "
      f"eta {np.round(strat.hmm.eta, 4).tolist()}")
print(f"  lambda {dict(strat.js.lam.round(4))}  l0 {strat.js.l0:+.4f}")
print(f"  (decay={DECAY} vs Cell 2's unweighted fit alpha {np.round(hmm.alpha, 4).tolist()})")

# ---------------------------------------------------------------- dry run over OOS
t0 = time.time()
W = {}
for d in oos_dates:
    W[d] = strat.generate_weights(panel.as_of(d), d)
W = pd.DataFrame(W).T
print(f"\ndry run: {len(oos_dates)} OOS bars in {time.time() - t0:.1f}s   "
      f"boundary solves cached: {len(strat._bnd_cache)}")

lg = pd.DataFrame(strat.log)
ent = lg[lg.event == "entry"]
exi = lg[lg.event == "exit"]
rej = lg[lg.event == "entry_rejected"]
print(f"\ntrades: {len(ent)} entries, {len(exi)} exits, {len(rej)} PredI signals REJECTED by "
      f"the b^E gate")
if len(ent):
    print(f"  direction: LONG {int((ent['dir'] == LONG).sum())}  SHORT {int((ent['dir'] == SHORT).sum())}")
    print(f"  entry gate: {dict(ent['gate'].value_counts())}")
    print(f"  entry regime: {dict(ent['regime'].value_counts())}")
if len(exi):
    print(f"  exit reason: {dict(exi['reason'].value_counts())}")
    print(f"  holding period (bars): mean {exi['held'].mean():.1f}  median {exi['held'].median():.0f}  "
          f"min {exi['held'].min()}  max {exi['held'].max()}")

# --- why does the OU exit never fire? distance to the boundary vs the trade's actual life
if len(ent) and ent["bL_at_entry"].notna().any():
    e = ent[ent["bL_at_entry"].notna()].copy()
    e["gap"] = np.where(e["dir"] == LONG, e["bL_at_entry"] - e["S"], e["S"] - e["bL_at_entry"])
    e["gap_in_bands"] = e["gap"] / e["band_width"]
    print(f"\nOU exit reachability ({len(e)} trades with a valid OU):")
    print(f"  distance from entry S to the OU exit boundary: median {e['gap'].median():.3f} "
          f"USD/bbl = {e['gap_in_bands'].median():.1f} x the PredI band width")
    print(f"  the PredI band re-cross sits INSIDE that gap, so it always fires first")
    print(f"  trades where the boundary was even on the right side of entry: "
          f"{int((e['gap'] > 0).sum())}/{len(e)}")

nz = (W.abs().sum(axis=1) > 1e-12)
print(f"\nexposure: in a position on {nz.sum()} / {len(W)} OOS bars = {nz.mean():.1%}")
print(f"  gross when in a position: mean {W[nz].abs().sum(axis=1).mean():.4f} "
      f"(spec's G_t normalisation puts this just under 1)")
print(f"  net when in a position:   mean {W[nz].sum(axis=1).mean():+.4f}")
print(f"  max |weight| any leg:     {W.abs().max().max():.4f} "
      f"(the DEFAULT RiskConfig would have clipped this at 0.20)")
print("\nweights on the first 3 in-position bars:")
print(W[nz].head(3).round(4).to_string())

cell4 = {
    "repr": repr(strat), "decay": DECAY, "regime_rule": REGIME_RULE,
    "n_entries": int(len(ent)), "n_exits": int(len(exi)), "n_entry_rejected": int(len(rej)),
    "exit_reasons": {k: int(v) for k, v in exi["reason"].value_counts().items()} if len(exi) else {},
    "direction": {"long": int((ent["dir"] == LONG).sum()), "short": int((ent["dir"] == SHORT).sum())} if len(ent) else {},
    "holding_bars": {"mean": float(exi["held"].mean()), "median": float(exi["held"].median()),
                     "min": int(exi["held"].min()), "max": int(exi["held"].max())} if len(exi) else {},
    "time_in_market": float(nz.mean()),
    "mean_gross_in_position": float(W[nz].abs().sum(axis=1).mean()) if nz.any() else 0.0,
    "max_abs_leg_weight": float(W.abs().max().max()),
    "lam": {k: float(v) for k, v in strat.js.lam.items()}, "l0": float(strat.js.l0),
    "alpha_decayed": strat.hmm.alpha.tolist(), "eta_decayed": strat.hmm.eta.tolist(),
}
Path("cell4_meta.json").write_text(json.dumps(cell4, indent=2), encoding="utf-8")
W.to_parquet("cell4_dryrun_weights.parquet")

# ---------------------------------------------------------------- plot
S_o = js.spread(prices).loc[oos_dates]
fig = go.Figure()
fig.add_trace(go.Scatter(x=S_o.index, y=S_o.values, name="S_t (OOS)",
                         line=dict(color=PAL[0], width=1.1)))
fig.add_hline(y=0.0, line=dict(color=GRAY, width=1, dash="dot"))
if len(ent):
    for dlab, dval, col, sym in [("open LONG", LONG, PAL[1], "triangle-up"),
                                 ("open SHORT", SHORT, PAL[7], "triangle-down")]:
        e = ent[ent["dir"] == dval]
        if len(e):
            fig.add_trace(go.Scatter(x=[str(pd.Timestamp(v).date()) for v in e["t"]],
                                     y=list(e["S"]), name=dlab, mode="markers",
                                     marker=dict(color=col, size=9, symbol=sym)))
if len(exi):
    fig.add_trace(go.Scatter(x=[str(pd.Timestamp(v).date()) for v in exi["t"]],
                             y=list(exi["S"]), name="close", mode="markers",
                             marker=dict(color=GRAY, size=6, symbol="x")))
fig.update_layout(
    title=f"OOS: {len(ent)} trades, {nz.mean():.0%} of bars in a position; "
          f"{int((ent['dir'] == LONG).sum())} long vs {int((ent['dir'] == SHORT).sum())} short "
          f"as S_t sits below zero",
    yaxis_title="S_t (USD/bbl)",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=100))
cellplot(fig, 4, "dryrun_trades")

lg["event"].value_counts()
