# Cell 5 — Turnover-control trial (alpha pipeline stage 6; skill skills/18-turnover-control.md)
# Decisions: D29 grid + pick rule declared before results (8 trials, K_cum_train 1,419 -> 1,427)
#            D30 rank scheme only | D31 per-coin hump band, k scaled to each coin's trailing one-way cost
from backtest.alpha_pipeline import turnover_control as tc

# ---- 1. point-in-time one-way cost per coin: trailing 168h median of (half bar-close spread + commission) ----------
cost1w = (half_bp2 + COMM_BPS).where(prices2.notna()).rolling(168, min_periods=24).median()
mean_cost = float(cost1w.stack().mean())
print(f"one-way cost, trailing-168h median (bp): " + ", ".join(f"{c} {cost1w[c].median():.1f}" for c in COINS)
      + f" | window mean {mean_cost:.1f}")

# ema-smoothed signals (library, causal: ewm adjust=False uses only past values)
EMA = {lam: tc.run(feat2, "ema", lam=lam) for lam in (0.5, 0.2, 0.05)}


def build_panel(f):
    return DataPanel(prices=prices2, volume=vol2,
                     features={"f004": f, "stale": stale.astype(float), "closed": closed.astype(float),
                               "cost1w": cost1w},
                     specs={"prices": FieldSpec(missing="ffill"), "volume": FieldSpec(missing="drop"),
                            "f004": FieldSpec(missing="drop"), "stale": FieldSpec(missing="drop"),
                            "closed": FieldSpec(missing="drop"), "cost1w": FieldSpec(missing="drop")},
                     check_outliers=False)


class F8StrategyTC(F8StrategyV3):
    """Cell 4 book + one turnover control:
       hump_k : per-coin no-trade band. A coin that is not closed/stale is only traded when its target weight differs
                from its ACTUAL weight by >= band_c = hump_k x cost_c(t) (cost in bp, trailing 168h median, PIT);
                otherwise it keeps its actual position ($0 traded). Expensive coins need a bigger move to be traded.
       every  : rebalance only every `every` bars (between rebalances positions drift, nothing is traded).
       (ema is applied to the f004 feature before it reaches the strategy.)"""

    def __init__(self, hump_k=None, every=1, label="", **kw):
        super().__init__("rank", **kw)
        self.hump_k, self.every, self.label = hump_k, every, label
        if every > 1:
            self.rebalance_frequency = lambda dates: dates[::every]

    def apply_risk(self, proposed, state, data):
        w = super().apply_risk(proposed, state, data)
        if self.hump_k is None:
            return w
        eq = state["equity"]
        cur = (state["positions"] / eq).reindex(w.index).fillna(0.0)
        band = (self.hump_k * data.feature("cost1w").iloc[-1]).reindex(w.index)
        small = (w - cur).abs() < band.fillna(np.inf)
        return w.where(~small, cur)

    def __repr__(self):
        return super().__repr__().replace("F8StrategyV3(", f"F8StrategyTC({self.label}, ")


# ---- 2. the declared grid (D29) ---------------------------------------------------------------------------------------
GRID = {}
for band in (0.05, 0.10, 0.15):
    GRID[f"hump_{band:.2f}"] = (F8StrategyTC(hump_k=band / mean_cost, label=f"hump avg band {band}, k={band / mean_cost:.5f}/bp"), feat2)
for lam in (0.5, 0.2, 0.05):
    GRID[f"ema_{lam}"] = (F8StrategyTC(label=f"ema lam={lam}"), EMA[lam])
for n in (4, 24):
    GRID[f"every_{n}h"] = (F8StrategyTC(every=n, label=f"rebalance every {n}h"), feat2)

R5 = {}
for name, (strat, f) in GRID.items():
    t0 = time.time()
    R5[name] = Engine(build_panel(f), strat, costs=costs, liquidity=liq, initial_capital=CAPITAL).run(start=g2[0])
    print(f"ran {name}: {repr(strat)}  [{time.time() - t0:.0f}s]")
R5 = {"baseline (Cell 4 rank_d0)": R["rank_d0"], **R5}

# ---- 3. checks: held coins untouched, tripwire ----------------------------------------------------------------------
for name, r in R5.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    diff = (r.gross_pnl - (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max()
    assert tr_held == 0 and diff < 1e-4, (name, tr_held, diff)
print("\nchecks: $0 traded on closed/stale coin-bars and engine gross == hand mid-to-mid, for all 9 runs")

# ---- 4. results ---------------------------------------------------------------------------------------------------
rows = {}
for name, r in R5.items():
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    rows[name] = {"gross bp/h": g_ret.mean() * 1e4, "cost bp/h": (r.costs / eq0).iloc[1:].mean() * 1e4,
                  "net bp/h": n_ret.mean() * 1e4,
                  "gross Sharpe": g_ret.mean() / g_ret.std() * np.sqrt(HPY),
                  "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
                  "turnover x/day": (r.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
                  "max |net w|": r.weights.sum(axis=1).abs().max(),
                  "unfilled $": float(r.unfilled.abs().sum().sum()), "final equity $": r.equity_curve.iloc[-1]}
T5 = pd.DataFrame(rows).T
print("\nTRAIN 2022-04-01 -> 2023-03-20, rank book, $100k, costs + liquidity on:")
print(T5.round(3).to_string())

# pick rule (D29): highest net Sharpe among the 8 trials; ties within 0.1 -> lower turnover
cand = T5.drop(index="baseline (Cell 4 rank_d0)")
best = cand["net Sharpe"].max()
tied = cand[cand["net Sharpe"] >= best - 0.1].sort_values("turnover x/day")
FROZEN5 = tied.index[0]
print(f"\nPICK (D29 rule): {FROZEN5} | net Sharpe {cand.loc[FROZEN5, 'net Sharpe']:.2f}, "
      f"net {cand.loc[FROZEN5, 'net bp/h']:+.2f} bp/h, turnover {cand.loc[FROZEN5, 'turnover x/day']:.2f}x/day"
      + (f" (ties within 0.1: {list(tied.index)})" if len(tied) > 1 else ""))
print(f"K_cum_train after this cell: 1,427")

# ---- 5. plot: how much gross edge survives as turnover falls -------------------------------------------------------
import plotly.graph_objects as go
fig = go.Figure()
fam = {"baseline": GRAY, "hump": PAL[0], "ema": PAL[1], "every": PAL[3]}
for name, row in T5.iterrows():
    key = next(k for k in fam if name.startswith(k))
    fig.add_trace(go.Scatter(x=[row["turnover x/day"]], y=[row["gross bp/h"]], mode="markers+text", text=[name],
                             textposition="top center", marker=dict(size=11, color=fam[key]), showlegend=False))
    fig.add_trace(go.Scatter(x=[row["turnover x/day"]], y=[row["cost bp/h"]], mode="markers",
                             marker=dict(size=8, color=fam[key], symbol="x"), showlegend=False))
fig.add_hline(y=0, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"Gross edge (dots) vs cost (x) per hour as turnover falls; best net: {FROZEN5} "
                        f"{cand.loc[FROZEN5, 'net bp/h']:+.2f} bp/h",
                  xaxis_title="turnover, x equity per day (log)", xaxis_type="log", yaxis_title="bp per hour")
cellplot(fig, 5, "gross_vs_turnover")
