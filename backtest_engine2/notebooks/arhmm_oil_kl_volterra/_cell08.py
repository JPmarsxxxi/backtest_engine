# Cell 8 — CPCV multi-path
# Stage 6 • skills: skills/06-splitters.md + skills/07-multipath.md
# Full 1957-bar panel: each fold re-estimates lambda AND the AR-HMM on its own train window.
# This deliberately breaks the spec's single frozen t_B split - that is the robustness question.
#
# CAVEAT recorded up front: generate_weights re-fits the AR-HMM every m bars from data.prices
# (everything <= t), so the purge applies to fit() but not to the online re-estimation. Still
# strictly point-in-time, but the folds are NOT independent in the way CPCV assumes. This
# measures "does it work in different test windows", not "does it work with independent training".

from backtest.splitters import CombinatorialPurgedCV                # noqa: E402
from backtest.engine import MultiPathEngine                         # noqa: E402

N_GROUPS, N_TEST_GROUPS, PURGE_BARS, EMBARGO_PCT = 6, 2, 5, 0.01
splitter = CombinatorialPurgedCV(n_splits=N_GROUPS, n_test_groups=N_TEST_GROUPS,
                                 purge_bars=PURGE_BARS, embargo_pct=EMBARGO_PCT)
print(f"CPCV n_groups={N_GROUPS} n_test_groups={N_TEST_GROUPS} purge={PURGE_BARS} "
      f"embargo_pct={EMBARGO_PCT}")
print(f"  splits {splitter.n_splits()}   paths {splitter.n_paths()}   "
      f"embargo_bars = int({len(panel.dates)} * {EMBARGO_PCT}) = "
      f"{int(len(panel.dates) * EMBARGO_PCT)}")
grp = len(panel.dates) / N_GROUPS
print(f"  group size ~{grp:.0f} bars ~= {grp / 234:.2f} yr; test set ~{N_TEST_GROUPS * grp:.0f} bars")
_splits = list(splitter.split(panel.dates))
print(f"  materialised {len(_splits)} (train, test) pairs; "
      f"train sizes {min(len(a) for a, _ in _splits)}-{max(len(a) for a, _ in _splits)}, "
      f"test sizes {min(len(b) for _, b in _splits)}-{max(len(b) for _, b in _splits)}")

proto = KLVolterraOilStrategy(
    t_B=T_B, numeraire=NUMERAIRE, var_lags=P["var_lags"], bandwidth_alpha=P["bandwidth_alpha"],
    m=P["m"], n_states=P["N"], ols_init_points=P["ols_init_points"],
    pi_11_init=P["pi_11_init"], pi_22_init=P["pi_22_init"], decay=DECAY,
    T_years=P["T"], r_annual=P["r"], n_volterra=P["N_volterra"],
    bars_per_year=BARS_PER_YEAR, regime_rule=REGIME_RULE, use_ou_exit=True)

mpe = MultiPathEngine(panel, proto, splitter, costs=costs, liquidity=liq,
                      initial_capital=CAPITAL)
t0 = time.time()
mpr = mpe.run(n_jobs=-1)
print(f"\nmulti-path run in {time.time() - t0 / 1:.1f}s -> "
      f"{mpr.n_splits} splits, {mpr.n_paths} paths")

# ---------------------------------------------------------------- per-path metrics
# NOTE: MultiPathResult.metrics_per_path() takes NO arguments and returns a LIST of
# MetricsReport at the default ann_factor=252 (backtest/engine/multi_path.py:35-43).
# We replicate it at ann_factor=234 (this panel's true bars/year) to stay consistent with Cell 7.
rows = []
for col in mpr.path_returns.columns:
    ret = mpr.path_returns[col].dropna()
    eq = mpr.path_equity[col].dropna()
    rp = compute_metrics(ret, eq, ann_factor=ANN)
    rows.append({"path": col, "n_obs": rp.n_obs, "total_return": rp.total_return,
                 "ann_return": rp.ann_return, "ann_vol": rp.ann_vol, "sharpe": rp.sharpe,
                 "psr": rp.psr, "max_drawdown": rp.max_drawdown,
                 "time_under_water": rp.time_under_water, "hit_rate": rp.hit_rate})
mp = pd.DataFrame(rows).set_index("path")
print("\nper-path metrics (ann_factor=234):")
print(mp.round(4).to_string())

agg = mpr.aggregate_metrics()          # engine default ann_factor=252
print("\naggregate across paths (engine's aggregate_metrics, ann_factor=252):")
for k in ["sharpe_mean", "sharpe_std", "sharpe_min", "sharpe_max", "total_return_mean",
          "max_drawdown_mean", "psr_mean", "turnover_mean", "total_costs_mean"]:
    if k in agg:
        print(f"  {k:24s} {agg[k]:>12.4f}")

sh = mp["sharpe"].astype(float)
print(f"\nSharpe across the {len(sh)} paths: "
      f"min {sh.min():+.3f}  median {sh.median():+.3f}  max {sh.max():+.3f}  "
      f"mean {sh.mean():+.3f}  sd {sh.std():.3f}")
print(f"  paths with Sharpe > 0: {int((sh > 0).sum())}/{len(sh)}")
print(f"  single-path OOS Sharpe for comparison: {rep.sharpe:.3f}")

# how many segment resets fired (the CPCV state-desync guard)?
print(f"\nsegment_reset guard: strategy prototype log is untouched "
      f"(deepcopy per split) - resets happen inside workers, "
      f"prototype pos={proto.pos}, trades={proto._n_trades}")

cell8 = {
    "n_groups": N_GROUPS, "n_test_groups": N_TEST_GROUPS, "purge_bars": PURGE_BARS,
    "embargo_pct": EMBARGO_PCT, "n_splits": int(mpr.n_splits), "n_paths": int(mpr.n_paths),
    "window": "full panel (1957 bars)", "ann_factor": ANN,
    "per_path": {c: {k: float(v) for k, v in mp[c].items()} for c in mp.columns},
    "aggregate_ann252": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                        for k, v in agg.items()},
    "sharpe_across_paths": {"min": float(sh.min()), "median": float(sh.median()),
                            "max": float(sh.max()), "mean": float(sh.mean()),
                            "sd": float(sh.std()), "n_positive": int((sh > 0).sum()),
                            "n_paths": int(len(sh))},
    "single_path_sharpe": float(rep.sharpe),
    "purge_caveat": "online EM re-fits from all data <= t, so purge applies to fit() only; "
                    "folds are PIT-clean but not independent.",
}
Path("cell8_cpcv.json").write_text(json.dumps(cell8, indent=2, default=str), encoding="utf-8")
mpr.path_equity.to_parquet("cell8_path_equity.parquet")

# ---------------------------------------------------------------- plot
pe = mpr.path_equity
fig = go.Figure()
for i, c in enumerate(pe.columns):
    fig.add_trace(go.Scatter(x=pe.index, y=pe[c].values, name=c,
                             line=dict(color=PAL[i % len(PAL)], width=1.3)))
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1, dash="dot"))
fig.update_layout(
    title=f"CPCV: {int((sh > 0).sum())}/{len(sh)} paths beat zero, Sharpe {sh.min():+.2f} to "
          f"{sh.max():+.2f} (median {sh.median():+.2f}) vs {rep.sharpe:.2f} single-path",
    yaxis_title="path equity (USD)",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=100))
cellplot(fig, 8, "cpcv_paths")

mp.round(4)
