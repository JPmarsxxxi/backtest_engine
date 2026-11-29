# === Cell 8 — MetricsReport (Stage 7, skills/08-metrics.md) ===
# skills/23: "Do not present the Skill 8 quick score as the verdict" - Cell 4's hand-rolled Sharpe
# is replaced here by the engine's own 21-field report. ann_factor = 5-min bars per year on a 24/7
# asset = 288 * 365 = 105,120 (NOT 252 - that would understate annualisation by ~20x).
from backtest.metrics import compute_metrics

BPY = 288 * 365
SERIES = {
    "clean 2020-09..2024-07": (res[("A_ftmo", "full")].returns, res[("A_ftmo", "full")].equity_curve,
                               res[("A_ftmo", "full")].costs, res[("A_ftmo", "full")].trades),
    "full span incl. decay":  (r_f.returns, r_f.equity_curve, r_f.costs, r_f.trades),
    "walk-forward OOS":       (OOS, (1 + OOS).cumprod() * CAP, None, None),
}
reps = {}
for k, (ret, eq, cst, trd) in SERIES.items():
    reps[k] = compute_metrics(ret, eq, costs=cst, trades=trd, ann_factor=BPY)

FIELDS = ["total_return", "ann_return", "ann_vol", "sharpe", "sharpe_ci_low", "sharpe_ci_high",
          "sortino", "calmar", "max_drawdown", "time_under_water", "longest_underwater",
          "hit_rate", "turnover", "margin", "var_5", "cvar_5", "modified_sharpe", "psr",
          "min_trl", "total_costs", "gross_pnl", "total_pnl", "n_obs"]
print("=" * 104)
print("METRICS — engine report. NOTE: engine returns exclude swap (Cell 3 option c); see the")
print("swap-adjusted line at the bottom.")
print("=" * 104)
hdr = f"{'field':<22}" + "".join(f"{k:>27}" for k in SERIES)
print(hdr); print("-" * len(hdr))
for f in FIELDS:
    row = f"{f:<22}"
    for k in SERIES:
        v = getattr(reps[k], f, None)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            row += f"{'--':>27}"
        elif f in ("total_return", "ann_return", "ann_vol", "max_drawdown", "time_under_water",
                   "hit_rate", "var_5", "cvar_5", "psr"):
            row += f"{v*100:>26.2f}%"
        elif f in ("total_costs", "gross_pnl", "total_pnl"):
            row += f"{v:>27,.0f}"
        elif f in ("n_obs", "longest_underwater", "min_trl"):
            row += f"{v:>27,.0f}"
        else:
            row += f"{v:>27.3f}"
    print(row)

print("\n" + "=" * 104)
print("SWAP-ADJUSTED (swap is a per-trade event, charged outside the composite)")
print("=" * 104)
for k, n_tr, sw in [("clean 2020-09..2024-07", len(trades["full"]), swaps["full"].mean()),
                    ("full span incl. decay", len(tr_f), TR.cost.mean() - 2 * COMM_BPS_SIDE - 2 * half_f.BTCUSD.reindex([t[0] for t in tr_f]).mean())]:
    r = reps[k]
    yrs = r.n_obs / BPY
    drag_pct = sw * n_tr / 1e4 * 100
    ann_adj = r.ann_return * 100 - drag_pct / yrs
    sh_adj = ann_adj / (r.ann_vol * 100) if r.ann_vol else np.nan
    print(f"  {k:<26} swap {sw:>5.2f} bp x {n_tr} trades = {drag_pct:>5.1f}% total"
          f"  -> ann return {r.ann_return*100:>6.2f}% to {ann_adj:>6.2f}%   Sharpe {r.sharpe:>5.2f} to {sh_adj:>5.2f}")

print("\n" + "=" * 104)
print("READ")
print("=" * 104)
rc, rf_, ro = reps["clean 2020-09..2024-07"], reps["full span incl. decay"], reps["walk-forward OOS"]
print(f"  min_trl (clean)  : {rc.min_trl:,.0f} bars = {rc.min_trl/BPY:.2f} yr of record needed for the Sharpe to be believable")
print(f"  we have          : {rc.n_obs:,} bars = {rc.n_obs/BPY:.2f} yr   -> {'SUFFICIENT' if rc.n_obs > rc.min_trl else 'INSUFFICIENT'}")
print(f"  PSR (clean)      : {rc.psr*100:.1f}%  = P(true Sharpe > 0)")
print(f"  Sharpe 95% CI    : clean [{rc.sharpe_ci_low:.2f}, {rc.sharpe_ci_high:.2f}]   full-span [{rf_.sharpe_ci_low:.2f}, {rf_.sharpe_ci_high:.2f}]")
print(f"  turnover         : clean {rc.turnover:.2f}   -> the cost base the commission is charged on")
print(f"  margin (bp/trade): clean {rc.margin*1e4:.1f}   full-span {rf_.margin*1e4:.1f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ks = list(SERIES)
ax[0].bar(range(3), [reps[k].sharpe for k in ks], color=[PAL[0], PAL[7], PAL[1]])
for i, k in enumerate(ks):
    ax[0].errorbar(i, reps[k].sharpe, yerr=[[reps[k].sharpe - reps[k].sharpe_ci_low],
                                            [reps[k].sharpe_ci_high - reps[k].sharpe]],
                   color="k", capsize=5, lw=1.2)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([k.split()[0] for k in ks])
ax[0].axhline(0, color="k", lw=.8); ax[0].set_ylabel("Sharpe")
ax[0].set_title("Sharpe with 95% CI (pre-swap)")
ax[1].bar(range(3), [reps[k].max_drawdown * 100 for k in ks], color=[PAL[0], PAL[7], PAL[1]])
ax[1].axhline(-10, color="k", ls="--", lw=1.4, label="FTMO 10% limit")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([k.split()[0] for k in ks])
ax[1].set_ylabel("max drawdown, %"); ax[1].set_title("drawdown vs the FTMO limit"); ax[1].legend(fontsize=8)
yb = rf_.yearly if isinstance(rf_.yearly, pd.DataFrame) else None
if yb is not None and len(yb):
    col = "ann_return" if "ann_return" in yb.columns else yb.columns[0]
    ax[2].bar(yb.index.astype(str), yb[col] * 100,
              color=[PAL[1] if v > 0 else PAL[7] for v in yb[col]])
    ax[2].axhline(0, color="k", lw=.8); ax[2].set_ylabel(f"{col}, %")
    ax[2].set_title("full span, by calendar year"); ax[2].tick_params(axis="x", rotation=45)
cellplot(fig, 8, "metrics")
