# Cell 5e — Edge-vs-cost gate, fixed (D46): hedge never offsets its own bet; exits need the edge to pay for them.
# Same 2 trials as 5d (H = 24h, 168h), re-measured: K_cum_train 1,445 -> 1,447.
RT1 = (half_bp2 + COMM_BPS) / 1e4                          # one-way cost, live bar-close spread
cheapest_other = pd.DataFrame({c: (2 * RT1).drop(columns=c).min(axis=1) for c in COINS})
GATE2 = {H: RT + beta.abs() * cheapest_other for H in H_LIST}


class F8EdgeGateV2(F8Strategy):
    """Per coin, per hour (PIT):
       enter at UNIT x sign(alpha)  if |alpha| > RT_c + |beta_c| x RT(cheapest other coin)          [full gate]
       hold                          while the edge against the position is below the one-way exit cost
       exit to flat                  if the edge against the position > one-way exit cost
       flip                          if the opposite side passes the full gate
       hedge                         book beta offset on the cheapest coin by live cost that is NOT in the basket and
                                     not closed/stale; rehedged when |residual beta| > tol or the hedge coin joins the
                                     basket. Closed / stale coins held untouched (D22/D25)."""
    rebalance_frequency = "daily"

    def __init__(self, H):
        super().__init__("rank")
        self.H = H
        self.core = pd.Series(0.0, index=COINS)
        self.hedge = pd.Series(0.0, index=COINS)
        self.last_w = pd.Series(0.0, index=COINS)
        self.log = {"enter": 0, "exit": 0, "flip": 0, "rehedge": 0, "hedge_switch": 0, "no_hedge_coin": 0}

    def generate_weights(self, data, t):
        return pd.Series(0.0, index=data.assets)

    def apply_risk(self, proposed, state, data):
        eq = state["equity"]
        cur = (state["positions"] / eq).reindex(COINS).fillna(0.0)
        # drift: split each coin's actual weight pro rata between its core and hedge parts
        for c in COINS:
            if self.last_w[c] != 0:
                k = cur[c] / self.last_w[c]
                self.core[c] *= k; self.hedge[c] *= k
        f = lambda n: data.feature(n).iloc[-1].reindex(COINS)
        a, g, b, rt1 = f(f"alpha{self.H}"), f(f"gate2_{self.H}"), f("beta").fillna(1.0), f("rt1")
        held = ((f("closed") > 0) | (f("stale") > 0)).fillna(False)
        for c in COINS:
            if held[c] or not np.isfinite(a[c]):
                continue
            p = self.core[c]
            if p == 0:
                if np.isfinite(g[c]) and abs(a[c]) > g[c]:
                    self.core[c] = UNIT * np.sign(a[c]); self.log["enter"] += 1
                continue
            against = -np.sign(p) * a[c]                      # expected edge against the current position
            if against > g[c]:
                self.core[c] = -UNIT * np.sign(p); self.log["flip"] += 1
            elif against > rt1[c]:
                self.core[c] = 0.0; self.log["exit"] += 1
        # hedge on the cheapest coin outside the basket
        resid = float((b * (self.core + self.hedge)).sum())
        conflict = bool(((self.hedge != 0) & (self.core != 0) & ~held).any())
        if abs(resid) > REHEDGE_TOL or conflict:
            old_h = set(self.hedge[(self.hedge != 0) & ~held].index)
            self.hedge[~held] = 0.0                              # unwind every tradable hedge leg
            free = [c for c in COINS if self.core[c] == 0 and not held[c] and np.isfinite(rt1[c])]
            if free:
                h = min(free, key=lambda c: rt1[c])
                self.hedge[h] = -float((b * self.core).sum() + (b * self.hedge).sum()) / b[h]
                self.log["rehedge"] += 1
                if old_h and h not in old_h:
                    self.log["hedge_switch"] += 1
            else:
                self.log["no_hedge_coin"] += 1                   # every coin is in the basket or held: unhedged
        overlap = (self.hedge != 0) & (self.core != 0) & ~held
        assert not overlap.any(), f"hedge offsets its own bet: {list(overlap[overlap].index)}"   # D46 dry-run rule
        w = self.core + self.hedge
        w[held] = cur[held]
        self.last_w = w.copy()
        return w

    def __repr__(self):
        return (f"F8EdgeGateV2(feature=f004@cef9dc81, H={self.H}h, edge=IC_trail{WIN}h(clip0) x vol x sqrt(H) x z, "
                f"gate=RT_c + |beta| x RT_cheapest_other, exit=against > one-way cost, flip=opposite passes gate, "
                f"unit={UNIT}, hedge=cheapest coin outside basket, tol {REHEDGE_TOL})")


feats = {"f004": feat2, "stale": stale.astype(float), "closed": closed.astype(float), "beta": beta, "rt1": RT1}
for H in H_LIST:
    feats[f"alpha{H}"] = ALPHA[H]; feats[f"gate2_{H}"] = GATE2[H]
PG2 = DataPanel(prices=prices2, volume=vol2, features=feats,
                specs={"prices": FieldSpec(missing="ffill"), **{k: FieldSpec(missing="drop") for k in ["volume", *feats]}},
                check_outliers=False)

R5E, LOGS = {}, {}
for H in H_LIST:
    s = F8EdgeGateV2(H); t0 = time.time()
    R5E[f"gateV2_H{H}"] = Engine(PG2, s, costs=costs, liquidity=None, initial_capital=CAPITAL).run(start=g2[0])
    LOGS[f"gateV2_H{H}"] = dict(s.log)
    print(f"ran gateV2_H{H}: {repr(s)}  [{time.time() - t0:.0f}s]\n   actions: {s.log}")

for name, r in R5E.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    diff = (r.gross_pnl - (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max()
    assert tr_held == 0 and diff < 1e-4, (name, tr_held, diff)
print("checks: $0 traded on closed/stale coin-bars, engine gross == hand mid-to-mid (both runs)")

rows = {}
for name, r in R5E.items():
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    w = r.positions.shift(1).div(eq0, axis=0)
    rows[name] = {"gross bp/h": g_ret.mean() * 1e4, "cost bp/h": (r.costs / eq0).iloc[1:].mean() * 1e4,
                  "net bp/h": n_ret.mean() * 1e4, "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
                  "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
                  "turnover x/day": (r.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
                  "avg gross": w.abs().sum(axis=1).mean(), "avg |book beta|": (w * beta).sum(axis=1).abs().mean(),
                  "hours invested": float((w.abs().sum(axis=1) > 1e-6).mean()),
                  "final equity $": r.equity_curve.iloc[-1]}
T5E = pd.DataFrame(rows).T
print("\nTRAIN 2022-04-01 -> 2023-03-20 (warm-up untraded), $100k, costs on, no cap — fixed gate:")
print(T5E.round(3).to_string())
r = R5E["gateV2_H24"]; w24 = r.positions.div(r.equity_curve, axis=0)
print("\nH24: share of invested hours holding each coin (long/short):",
      {c: f"{(w24[c] > 1e-6).mean():.0%}/{(w24[c] < -1e-6).mean():.0%}" for c in COINS})
print(f"\nfrozen weekly book (Cell 5b every_168h): net Sharpe {num.loc['every_168h', 'net Sharpe']:.2f}, "
      f"net {num.loc['every_168h', 'net bp/h']:+.3f} bp/h")
best5e = T5E["net Sharpe"].idxmax()
beats5e = T5E.loc[best5e, "net Sharpe"] > num.loc["every_168h", "net Sharpe"]
print(f"best fixed-gate run: {best5e} (net Sharpe {T5E.loc[best5e, 'net Sharpe']:.2f}) -> "
      + ("BEATS the frozen weekly book on TRAIN -> eligible for its own VAL check (D44)" if beats5e
         else "does NOT beat the frozen weekly book -> no VAL (D44)"))
print("K_cum_train after this cell: 1,447")

import plotly.graph_objects as go
fig = go.Figure()
for i, (name, rr) in enumerate(R5E.items()):
    fig.add_trace(go.Scatter(x=rr.equity_curve.index, y=rr.equity_curve, name=f"{name} net", line=dict(color=PAL[i], width=1.8)))
fig.add_trace(go.Scatter(x=R5B["every_168h"].equity_curve.index, y=R5B["every_168h"].equity_curve,
                         name="frozen weekly (5b)", line=dict(color=GRAY, width=1.4, dash="dot")))
fig.add_hline(y=CAPITAL, line=dict(color="#222", width=1))
fig.update_layout(title=f"Fixed edge-vs-cost gate, TRAIN net equity; best {best5e} {T5E.loc[best5e, 'net bp/h']:+.3f} bp/h "
                        f"vs frozen weekly {num.loc['every_168h', 'net bp/h']:+.3f}",
                  yaxis_title="equity, $", legend=dict(orientation="h", y=1.1))
cellplot(fig, 5, "edge_gate_fixed_equity")
