# Cell 5d — Edge-vs-cost gate with a BTC beta hedge (D43, D44, D45). 2 trials (H = 24h, 168h): K_cum_train 1,443 -> 1,445.
# Everything point-in-time: trailing 720h vol / beta, trailing IC on COMPLETED H-hour returns only, live bar-close spread.
H_LIST = (24, 168)
WIN = 720
UNIT, REHEDGE_TOL = 0.10, 0.05

r1 = px.pct_change(fill_method=None)                       # hourly returns on the carried price (0 during closures)
mkt1 = r1.mean(axis=1)
sig = r1.rolling(WIN, min_periods=WIN).std()
beta = pd.DataFrame({c: r1[c].rolling(WIN, min_periods=WIN).cov(mkt1) for c in COINS}).div(
    mkt1.rolling(WIN, min_periods=WIN).var(), axis=0)
zf = feat2.sub(feat2.mean(axis=1), axis=0).div(feat2.std(axis=1), axis=0)


def xs_ic(F, R, min_n=6):
    m = F.notna() & R.notna()
    rf = F.where(m).rank(axis=1); rr = R.where(m).rank(axis=1)
    rf = rf.sub(rf.mean(axis=1), axis=0); rr = rr.sub(rr.mean(axis=1), axis=0)
    ic = (rf * rr).sum(axis=1) / np.sqrt((rf ** 2).sum(axis=1) * (rr ** 2).sum(axis=1))
    return ic.where(m.sum(axis=1) >= min_n)


RT = 2 * (half_bp2 + COMM_BPS) / 1e4                       # round trip, fraction, live bar-close spread
ALPHA, GATE, ICT = {}, {}, {}
for H in H_LIST:
    fwd = px.shift(-H) / px - 1                            # H-hour forward return from bar t (used only once completed)
    ic_s = xs_ic(feat2, fwd)
    ic_t = ic_s.shift(H).rolling(WIN, min_periods=WIN).mean().clip(lower=0)   # at t: signals s <= t-H only
    ICT[H] = ic_t
    ALPHA[H] = zf.mul(ic_t, axis=0) * sig * np.sqrt(H)     # Grinold: E[r_H] = IC x vol x sqrt(H) x z
    gc = RT + beta.abs().mul(RT["BTC"], axis=0)
    gc["BTC"] = RT["BTC"]
    GATE[H] = gc

# PIT proof for the IC: the H-hour return of signal hour s ends at s+H; ic_t at t uses s <= t-H
t_chk = g2[3000]
print(f"PIT check: IC used at {t_chk} averages signal hours up to {t_chk - pd.Timedelta(hours=24)} for H=24 "
      f"(their returns end by {t_chk})")


class F8EdgeGate(F8Strategy):
    """Gate: coin c is held only while its expected H-hour edge beats its round-trip cost + the cost of hedging it.
    Enter at UNIT when |alpha_c| > gate_c; hold (no trade) while alpha keeps the position's sign; exit when it flips
    (re-enter the other side only if that side passes the gate). Closed / stale coins are held untouched (D22/D25).
    Hedge: BTC position offsets the book's beta (trailing 720h beta to the EW market); rehedged only when
    |residual beta| > REHEDGE_TOL. BTC's own gated position and the hedge share one BTC line."""
    rebalance_frequency = "daily"                              # every hourly bar

    def __init__(self, H):
        super().__init__("rank")
        self.H = H
        self.core = None                                      # gated (non-hedge) weights, incl. BTC's own
        self.hedge = 0.0
        self.last_btc_target = 0.0

    def generate_weights(self, data, t):
        return pd.Series(0.0, index=data.assets)

    def apply_risk(self, proposed, state, data):
        eq = state["equity"]
        cur = (state["positions"] / eq).reindex(COINS).fillna(0.0)
        if self.core is None:
            self.core = pd.Series(0.0, index=COINS)
        # drift: non-BTC core = actual; BTC line split pro rata between core and hedge
        for c in COINS:
            if c != "BTC":
                self.core[c] = cur[c]
        if self.last_btc_target != 0:
            k = cur["BTC"] / self.last_btc_target
            self.core["BTC"] *= k; self.hedge *= k
        a = data.feature(f"alpha{self.H}").iloc[-1].reindex(COINS)
        g = data.feature(f"gate{self.H}").iloc[-1].reindex(COINS)
        b = data.feature("beta").iloc[-1].reindex(COINS)
        held = ((data.feature("closed").iloc[-1] > 0) | (data.feature("stale").iloc[-1] > 0)).reindex(COINS).fillna(False)
        for c in COINS:
            if held[c]:
                continue
            pos = self.core[c]
            ac, gcst = a[c], g[c]
            if pos != 0 and np.isfinite(ac) and np.sign(ac) == np.sign(pos):
                continue                                         # edge still on our side: hold, no trade
            new = 0.0
            if np.isfinite(ac) and np.isfinite(gcst) and abs(ac) > gcst:
                new = UNIT * np.sign(ac)                         # gate passed: enter / flip
            self.core[c] = new
        # hedge: neutralise the book's beta with BTC
        bb = b.fillna(1.0)
        resid = float((bb * self.core).sum() + bb["BTC"] * self.hedge)
        if not held["BTC"] and abs(resid) > REHEDGE_TOL:
            self.hedge = -float((bb * self.core).sum()) / bb["BTC"]
        w = self.core.copy()
        w["BTC"] = self.core["BTC"] + self.hedge
        for c in COINS:                                          # held coins: exactly their actual weight
            if held[c]:
                w[c] = cur[c]
        self.last_btc_target = w["BTC"]
        return w

    def __repr__(self):
        return (f"F8EdgeGate(feature=f004@cef9dc81, H={self.H}h, edge=IC_trail{WIN}h(clip0) x vol{WIN}h x sqrt(H) x z, "
                f"gate=RT_live + |beta| x RT_BTC, unit={UNIT}, hedge=BTC beta{WIN}h tol {REHEDGE_TOL}, hold=closed|stale)")


def gate_panel():
    feats = {"f004": feat2, "stale": stale.astype(float), "closed": closed.astype(float), "beta": beta}
    for H in H_LIST:
        feats[f"alpha{H}"] = ALPHA[H]; feats[f"gate{H}"] = GATE[H]
    return DataPanel(prices=prices2, volume=vol2, features=feats,
                     specs={"prices": FieldSpec(missing="ffill"), **{k: FieldSpec(missing="drop") for k in ["volume", *feats]}},
                     check_outliers=False)


PG = gate_panel()
R5D = {}
for H in H_LIST:
    s = F8EdgeGate(H); t0 = time.time()
    R5D[f"gate_H{H}"] = Engine(PG, s, costs=costs, liquidity=None, initial_capital=CAPITAL).run(start=g2[0])
    print(f"ran gate_H{H}: {repr(s)}  [{time.time() - t0:.0f}s]")

# ---- checks ---------------------------------------------------------------------------------------------------
for name, r in R5D.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    diff = (r.gross_pnl - (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max()
    assert tr_held == 0 and diff < 1e-4, (name, tr_held, diff)
print("checks: $0 traded on closed/stale coin-bars, engine gross == hand mid-to-mid (both runs)")

# ---- gate diagnostics + results ---------------------------------------------------------------------------------
for H in H_LIST:
    pas = (ALPHA[H].abs() > GATE[H])
    live_h = ICT[H].notna()
    print(f"\nH={H}h: trailing IC (clipped) median {ICT[H].median():.4f}, share of hours IC>0 {(ICT[H] > 0).mean():.0%} | "
          f"gate pass rate by coin (hours after warm-up): "
          + ", ".join(f"{c} {pas[c][live_h].mean():.1%}" for c in COINS))
    a_bp = (ALPHA[H].abs() * 1e4)[live_h]; g_bp = (GATE[H] * 1e4)[live_h]
    print(f"   median |expected edge| vs gate (bp over {H}h): " + ", ".join(f"{c} {a_bp[c].median():.1f}/{g_bp[c].median():.1f}" for c in COINS))

rows = {}
for name, r in R5D.items():
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    w = r.positions.shift(1).div(eq0, axis=0)
    book_beta = (w * beta).sum(axis=1)
    rows[name] = {"gross bp/h": g_ret.mean() * 1e4, "cost bp/h": (r.costs / eq0).iloc[1:].mean() * 1e4,
                  "net bp/h": n_ret.mean() * 1e4, "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
                  "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
                  "turnover x/day": (r.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
                  "avg gross": w.abs().sum(axis=1).mean(), "avg |book beta|": book_beta.abs().mean(),
                  "hours invested": float((w.abs().sum(axis=1) > 1e-6).mean()),
                  "market part bp/h": ((w.sum(axis=1)) * mkt1).iloc[1:].mean() * 1e4,
                  "final equity $": r.equity_curve.iloc[-1]}
T5D = pd.DataFrame(rows).T
print("\nTRAIN 2022-04-01 -> 2023-03-20 (first ~720h+H = warm-up, no trades), $100k, costs on, no cap:")
print(T5D.round(3).to_string())
print(f"\nfrozen weekly book (Cell 5b every_168h) for comparison: net Sharpe {num.loc['every_168h', 'net Sharpe']:.2f}, "
      f"net {num.loc['every_168h', 'net bp/h']:+.3f} bp/h")
best5d = T5D["net Sharpe"].idxmax()
beats = T5D.loc[best5d, "net Sharpe"] > num.loc["every_168h", "net Sharpe"]
print(f"best gate run: {best5d} (net Sharpe {T5D.loc[best5d, 'net Sharpe']:.2f}) -> "
      f"{'BEATS the frozen weekly book on TRAIN -> eligible for its own VAL check (D44)' if beats else 'does NOT beat the frozen weekly book -> no VAL (D44)'}")
print("K_cum_train after this cell: 1,445")

import plotly.graph_objects as go
fig = go.Figure()
for i, (name, r) in enumerate(R5D.items()):
    fig.add_trace(go.Scatter(x=r.equity_curve.index, y=r.equity_curve, name=f"{name} net", line=dict(color=PAL[i], width=1.8)))
fig.add_trace(go.Scatter(x=R5B["every_168h"].equity_curve.index, y=R5B["every_168h"].equity_curve,
                         name="frozen weekly (5b)", line=dict(color=GRAY, width=1.4, dash="dot")))
fig.add_hline(y=CAPITAL, line=dict(color="#222", width=1))
fig.update_layout(title=f"Edge-vs-cost gate + BTC beta hedge, TRAIN net equity; best {best5d} "
                        f"{T5D.loc[best5d, 'net bp/h']:+.2f} bp/h vs frozen weekly {num.loc['every_168h', 'net bp/h']:+.2f}",
                  yaxis_title="equity, $", legend=dict(orientation="h", y=1.1))
cellplot(fig, 5, "edge_gate_equity")
