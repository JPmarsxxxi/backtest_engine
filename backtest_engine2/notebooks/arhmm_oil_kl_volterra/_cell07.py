# Cell 7 — Metrics
# Stage 7 • skill: skills/08-metrics.md
# ann_factor = 234, not the 252 default: this panel is the SHFE n ICE n NYMEX intersection and
# runs 234.4 bars/year (2023/24/25 = 233/233/235). 252 would overstate ann_return 7.7% and
# Sharpe 3.8%. Both are reported so the numbers stay comparable with other implementations.

from backtest.metrics import compute_metrics                      # noqa: E402
from scipy.stats import skew, kurtosis                            # noqa: E402

ANN = 234
rets = result.returns
rep = compute_metrics(rets, result.equity_curve, costs=result.costs,
                      trades=result.trades, ann_factor=ANN)
rep252 = compute_metrics(rets, result.equity_curve, costs=result.costs,
                         trades=result.trades, ann_factor=252)

print(rep)
print(f"\n--- same series at the engine default ann_factor=252 (for comparability) ---")
print(f"  ann_return {rep252.ann_return:+.4%} (vs {rep.ann_return:+.4%} at 234)")
print(f"  ann_vol    {rep252.ann_vol:.4%} (vs {rep.ann_vol:.4%})")
print(f"  sharpe     {rep252.sharpe:.4f}   (vs {rep.sharpe:.4f})")
print(f"  psr        {rep252.psr:.4f}   (vs {rep.psr:.4f})")

# ---------------------------------------------------------------- calendar years
print("\ncalendar-year table:")
print(rep.yearly.round(4).to_string() if rep.yearly is not None else "  (no dated index)")

# ---------------------------------------------------------------- concentration
r = rets.dropna()
cut = pd.Timestamp("2026-02-01")
eq = result.equity_curve
tot = eq.iloc[-1] / eq.iloc[0] - 1
pre = eq.loc[:cut].iloc[-1] / eq.iloc[0] - 1
top5 = r.nlargest(5)
print(f"\nCONCENTRATION — the number that decides this backtest:")
print(f"  total net return           {tot:+.2%} over {len(r)} bars")
print(f"  return through {cut.date()}   {pre:+.2%}   ({(eq.index[eq.index <= cut].size)} bars = "
      f"{eq.index[eq.index <= cut].size / len(eq):.0%} of the sample)")
print(f"  share of profit after that {(tot - pre) / tot:.1%}")
print(f"  top 5 days sum             {top5.sum():+.2%} of {r.sum():+.2%} total simple-return sum "
      f"= {top5.sum() / r.sum():.1%}")
print(f"  top 5 days: " + ", ".join(f"{d.date()} {v:+.2%}" for d, v in top5.items()))
print(f"  skew {skew(r):+.2f}   excess kurtosis {kurtosis(r):+.2f}   "
      f"(a normal series would be 0 / 0)")
print(f"  -> plain `sharpe` assumes near-normality; read `modified_sharpe` "
      f"({rep.modified_sharpe:.3f}) and `psr` ({rep.psr:.4f}) instead")

print(f"\nPSR at several thresholds (P[true SR > sr_star] given this sample):")
for s in [0.0, 0.5, 1.0]:
    print(f"  sr_star {s:.1f} -> psr {rep.psr_at(s):.4f}")
print(f"MinTRL vs sr_star=0: {rep.min_trl:.0f} bars "
      f"({rep.min_trl / ANN:.1f} yrs at {ANN} bars/yr); we have {rep.n_obs} bars "
      f"-> {'SUFFICIENT' if rep.n_obs >= rep.min_trl else 'INSUFFICIENT'}")

cell7 = {"ann_factor": ANN, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                               for k, v in rep.to_dict().items()},
         "sharpe_at_252": float(rep252.sharpe), "ann_return_at_252": float(rep252.ann_return),
         "psr_at_252": float(rep252.psr),
         "concentration": {"total_return": float(tot), "return_through_2026_02": float(pre),
                           "profit_share_after_2026_02": float((tot - pre) / tot),
                           "top5_day_sum": float(top5.sum()),
                           "top5_share_of_return_sum": float(top5.sum() / r.sum()),
                           "top5_days": {str(d.date()): float(v) for d, v in top5.items()},
                           "skew": float(skew(r)), "excess_kurtosis": float(kurtosis(r))},
         "psr_at": {str(s): float(rep.psr_at(s)) for s in [0.0, 0.5, 1.0]}}
Path("cell7_metrics.json").write_text(json.dumps(cell7, indent=2, default=str), encoding="utf-8")

# ---------------------------------------------------------------- plot
dd = eq / eq.cummax() - 1.0
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                    vertical_spacing=0.06, subplot_titles=("", "drawdown"))
fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="net equity",
                         line=dict(color=PAL[0], width=1.6)), row=1, col=1)
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1, dash="dot"), row=1, col=1)
fig.add_vline(x=str(cut.date()), line=dict(color=PAL[5], width=1.2, dash="dash"), row=1, col=1)
fig.add_annotation(x=str(cut.date()), y=1.0, yref="paper", yanchor="bottom", xanchor="right",
                   text=f"{pre:+.1%} to here  |  ", showarrow=False,
                   font=dict(color=PAL[5], size=11))
fig.add_annotation(x=str(cut.date()), y=1.0, yref="paper", yanchor="bottom", xanchor="left",
                   text=f"  {(tot - pre) / tot:.0%} of all profit after",
                   showarrow=False, font=dict(color=PAL[5], size=11))
fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="drawdown", fill="tozeroy",
                         line=dict(color=PAL[7], width=1.0), showlegend=False), row=2, col=1)
fig.update_yaxes(title_text="equity (USD)", row=1, col=1)
fig.update_yaxes(title_text="drawdown", tickformat=".0%", row=2, col=1)
fig.update_layout(
    title=f"Sharpe {rep.sharpe:.2f} but flat for 3.6 years: {(tot - pre) / tot:.0%} of profit "
          f"lands after Feb-2026, top 5 days = {top5.sum() / r.sum():.0%} of the total",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=110))
cellplot(fig, 7, "metrics_equity_drawdown")

rep.yearly.round(4) if rep.yearly is not None else rep.to_dict()
