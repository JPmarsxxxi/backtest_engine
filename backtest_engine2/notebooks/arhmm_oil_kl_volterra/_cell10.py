# Cell 10 — Causal graph + trial registry + verdict
# Stage 10 • skill: skills/11-registry.md

from backtest.registry import TrialRegistry, strategy_hash, dataset_id_for   # noqa: E402
import matplotlib.pyplot as plt                                             # noqa: E402

# ---------------------------------------------------------------- causal graph
# The mechanism the merged spec CLAIMS, annotated with what this backtest measured on each link.
fig_cg, ax = plt.subplots(figsize=(12.6, 5.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")
nodes = {
    "legs":  (10, 46, "Brent / WTI / Shanghai\nfutures (3 legs)"),
    "coint": (10, 25, "Johansen spread\nS = l0 + sum li Fi\nweekly, frozen at t_B"),
    "hmm":   (34, 25, "N=2 AR-HMM on S\nfilter EM, rho=0.99863"),
    "band":  (58, 40, "PredI band breach\nE[S] +/- 1.28 sd"),
    "ou":    (58, 11, "OU free boundaries\nb_E = x*, b_L(tau)"),
    "pos":   (80, 25, "position in lambda\nw = +/- li Fi / G"),
    "pnl":   (94, 25, "reversion\nP&L"),
}
for key, (x, y, lab) in nodes.items():
    col = GRAY if key == "ou" else PAL[0]
    ax.add_patch(plt.Rectangle((x - 8.6, y - 5.4), 17.2, 10.8, fc="white", ec=col, lw=1.6, zorder=2))
    ax.text(x, y, lab, ha="center", va="center", fontsize=8.0, zorder=3)


def _arrow(a, b, text="", dy=1.8, col=GRAY, style="-"):
    x1, y1, _ = nodes[a]
    x2, y2, _ = nodes[b]
    ax.annotate("", xy=(x2 - 8.8, y2), xytext=(x1 + 8.8, y1),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.3, linestyle=style,
                                connectionstyle="arc3,rad=0.05"), zorder=1)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", fontsize=7.3,
                color=col, zorder=4)


_arrow("legs", "coint", "Johansen rank = 1 confirmed", dy=1.2)
_arrow("coint", "hmm", "PredI 20.0% vs 20% nominal")
_arrow("hmm", "band", "regime sets band width")
_arrow("hmm", "ou", "Remark 2.1 map")
_arrow("band", "pos", "109 entries")
_arrow("ou", "pos", "1 of 108 exits", style="--")
_arrow("pos", "pnl", "+62.9 bp gross\n-44.6 bp cost", dy=2.4)
ax.text(50, 55.5, "Claimed mechanism, annotated with what this backtest measured",
        ha="center", fontsize=11, fontweight="bold")
ax.text(50, 2.6, "grey / dashed = the a-1701 half of the merge: 1 of 108 exits, 11 of 120 entries gated",
        ha="center", fontsize=8.4, color=GRAY, style="italic")
CG_PATH = str(Path("plots/causal_graph.png").resolve())
fig_cg.savefig(CG_PATH, bbox_inches="tight", dpi=130)
plt.show()
plt.close(fig_cg)
print(f"causal graph -> {CG_PATH}   exists={Path(CG_PATH).exists()}")

# ---------------------------------------------------------------- registry
REG_DIR = ROOT / "trial_store"
reg = TrialRegistry(str(REG_DIR))
before = len(reg.list())
trial_id = reg.log(result, strat_run, panel, causal_graph_path=CG_PATH,
                   family="arhmm_oil_kl_volterra")
after = reg.list()
print(f"\nlogged trial_id={trial_id}   store {before} -> {len(after)} rows   dir {REG_DIR}")
row = [t for t in after if t["id"] == trial_id][0]
for k in ("id", "strategy_class", "strategy_hash", "family", "dataset_id", "test_start",
          "test_end", "n_obs", "sharpe", "psr", "max_drawdown", "exploratory"):
    print(f"  {k:16s} {row[k]}")
print(f"  strategy_hash re-check {strategy_hash(strat_run)}   dataset_id {dataset_id_for(panel)}")

# ---------------------------------------------------------------- verdict
mdd_mean = cell8["aggregate_ann252"].get("max_drawdown_mean", float("nan"))
verdict = {
    "spec": SPEC["name"],
    "implementation": "independent re-implementation, written blind to "
                      "notebooks/arhmm_oil_faithful/faithful_strategy.py",
    "trial_id": int(trial_id), "family": "arhmm_oil_kl_volterra",
    "tier": "REJECT",
    "headline": {
        "total_return": float(rep.total_return), "ann_return": float(rep.ann_return),
        "sharpe_ann234": float(rep.sharpe), "sharpe_ann252": float(rep252.sharpe),
        "sharpe_ci": [float(rep.sharpe_ci_low), float(rep.sharpe_ci_high)],
        "psr_vs_0": float(rep.psr), "dsr_K8": float(cell9["dsr_headline"]),
        "max_drawdown": float(rep.max_drawdown), "total_costs": float(result.costs.sum()),
        "gross_bp_per_trade": cell6["gross_tripwire_bp_per_trade"],
        "gross_tripwire_t": cell6["gross_tripwire_t"], "n_trades": cell6["n_entries"],
    },
    "why_reject": [
        f"DSR at the honest trial count K={cell9['K_headline']} is {cell9['dsr_headline']:.4f} - a "
        f"coin flip against what luck alone produces across that many trials. It is already below "
        f"0.95 even at K=1 ({cell9['dsr_curve']['1']:.4f}).",
        f"Sharpe 95% CI [{rep.sharpe_ci_low:.3f}, {rep.sharpe_ci_high:.3f}] includes zero.",
        f"MinTRL needs {rep.min_trl:.0f} bars = {rep.min_trl / 234:.1f} yr; we have {rep.n_obs} "
        f"bars = {rep.n_obs / 234:.1f} yr. Track record INSUFFICIENT.",
        f"CPCV: Sharpe falls from {rep.sharpe:.3f} single-path to a median {cell8['sharpe_across_paths']['median']:.3f} "
        f"across folds, with mean path max-drawdown {mdd_mean:.2f} vs {rep.max_drawdown:.3f}. "
        f"The headline sits at the top of the fold distribution, not the middle.",
        "Top 5 of 956 days produce ~90% of the total return sum.",
        "2022 and 2024 out-of-sample returns swing ~5 percentage points on a single 2020 "
        "training-set observation (the WTI negative print) - fragile to one data point four "
        "years before the test window.",
    ],
    "merge_specific_finding": {
        "claim": "a-1701-00875 supplies an optimal-stopping exit that fixes a-2309-00875's "
                 "exit_unspecified structural flag.",
        "measured": f"The a-1701 half contributed essentially nothing. Its exit boundary fired "
                    f"{cell6['exit_reasons'].get('ou_boundary', 0)} time(s) in {cell6['n_exits']} "
                    f"exits; the rest were PredI band re-crosses. "
                    "Its entry boundary is provably the CONSTANT x* at zero fee (the entry driver "
                    "-H(x) is time-independent), so the 'PredI gated by a Volterra entry boundary' "
                    f"novelty reduces to 'PredI gated by S <= x*', which rejected {cell4['n_entry_rejected']} "
                    f"of {cell4['n_entry_rejected'] + cell4['n_entries']} signals. "
                    "In simulation at daily monitoring the boundary also fails to beat a constant "
                    "threshold in either regime (-5.37 fast, -0.01 slow).",
        "why": "a-1701 assumes continuous monitoring. Measured, the three legs trade simultaneously "
               "only ~5 h/day, so the spread has no value ~19 h/day and the continuous hitting time "
               "is not well defined. Median holding period is 1 bar while the OU boundary sits a "
               "median 2.8 PredI band-widths away - unreachable by construction.",
        "verdict_on_merge": "The merge's central claim is not supported. What was tested is "
                            "a-2309-00875's PredI strategy alone.",
    },
    "what_did_work": [
        f"Gross mid-to-mid tripwire PASSES: {cell6['gross_tripwire_bp_per_trade']:+.2f} bp/trade at "
        f"settlement prices with zero costs, t={cell6['gross_tripwire_t']:+.1f}, "
        f"n={cell6['gross_tripwire_n']}. The edge is real, not quote mechanics.",
        "Johansen rank=1 gate passes; PredI band calibration 20.0% observed vs 20% nominal - strong "
        "evidence the AR-HMM and filter-based EM are correctly specified.",
        f"Costs are what kill it: gross +{result.gross_pnl.sum() / CAPITAL:.1%} -> net "
        f"+{rep.total_return:.1%}. Costs took "
        f"{result.costs.sum() / result.gross_pnl.sum():.0%} of gross profit, and Shanghai's "
        "53.71 bps is two thirds of the cost while being 28% of the position.",
    ],
    "scope_deviations": meta["scope_deviation"] + [
        f"Price floored at {PRICE_FLOOR} on {N_FLOORED} bar(s) {FLOORED_AT}: required because the "
        "engine marks to market with price ratios, undefined across a sign change. Caps that leg's "
        "loss at -100% where the true loss was -306%, so it flatters the strategy on that bar.",
    ],
    "engine_and_doc_issues_found": [
        "Engine cannot mark-to-market a negative price (ratio-based MTM, engine.py:294-298). "
        "Unfloored, CPCV equity reached -4.2M USD.",
        "skills/01-data.md documents outlier_report(threshold=); the parameter is mad_threshold "
        "(backtest/data/panel.py:166).",
        "skills/07-multipath.md says metrics_per_path returns a DataFrame and accepts ann_factor; "
        "it takes no arguments and returns a list of MetricsReport (multi_path.py:35-43).",
    ],
    "K_ledger": cell9["ledger"], "K_headline": cell9["K_headline"],
    "dsr_curve": cell9["dsr_curve"],
    "ann_factor_note": "234 bars/yr (SHFE n ICE n NYMEX intersection), not the engine default 252.",
    "train_window": {"start": str(train_dates[0].date()), "end": str(train_dates[-1].date()),
                     "n_bars": int(len(train_dates))},
    "deferred_stages": {"risk": "skipped - RiskConfig deliberately permissive so the cointegration "
                                "hedge ratio survives; no overlay tested",
                        "monte_carlo": "not run - DSR already rejects at K=8"},
}
Path("cell10_verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")
print(f"\nTIER: {verdict['tier']}")
for w in verdict["why_reject"]:
    print(f"  - {w}")

# ---------------------------------------------------------------- plot
labels = ["gross PnL", "costs", "net PnL"]
vals = [float(result.gross_pnl.sum()), -float(result.costs.sum()), float(result.pnl.sum())]
fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[PAL[1], PAL[7], PAL[0]],
                       text=[f"{v:+,.0f}" for v in vals], textposition="outside"))
fig.add_hline(y=0, line=dict(color=GRAY, width=1))
fig.update_layout(
    title=f"REJECT: the gross edge is real ({cell6['gross_tripwire_bp_per_trade']:+.1f} bp/trade, "
          f"t={cell6['gross_tripwire_t']:+.1f}) but costs take "
          f"{result.costs.sum() / result.gross_pnl.sum():.0%} of it and DSR at K="
          f"{cell9['K_headline']} is {cell9['dsr_headline']:.2f}",
    yaxis_title="USD over the out-of-sample window", showlegend=False, margin=dict(t=110))
cellplot(fig, 10, "verdict")

pd.Series({"trial_id": trial_id, "tier": verdict["tier"], "sharpe": round(rep.sharpe, 4),
           "psr": round(rep.psr, 4), "dsr_K8": round(cell9["dsr_headline"], 4),
           "gross_bp_per_trade": round(cell6["gross_tripwire_bp_per_trade"], 2)})
