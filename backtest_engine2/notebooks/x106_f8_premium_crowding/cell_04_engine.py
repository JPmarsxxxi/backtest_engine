# Cell 4 — Single-path engine (stage 4; skill skills/05-engine-single-path.md)
# Decisions: D24 four runs (rank/top3 x delay 0/1), K += 4 | D25 hold through closures via engine hooks
#            (FieldSpec ffill + `closed` feature + apply_risk hold) | D26 compounding on | D27 no position cap
from backtest.engine import Engine
from backtest.risk import RiskConfig

# ---- 1. panel with D25 hooks -------------------------------------------------------------------------------------
closed = prices2.isna()                                     # FTMO closure hours + D21 bad bars (original price NaN)
print(f"closed coin-bars (price carried, no trading): {int(closed.sum().sum()):,} | stale coin-bars: {int(stale.sum().sum())}")
panel = DataPanel(prices=prices2, volume=vol2,
                  features={"f004": feat2, "stale": stale.astype(float), "closed": closed.astype(float)},
                  specs={"prices": FieldSpec(missing="ffill"),           # D25: engine never sees NaN -> never liquidates
                         "volume": FieldSpec(missing="drop"), "f004": FieldSpec(missing="drop"),
                         "stale": FieldSpec(missing="drop"), "closed": FieldSpec(missing="drop")},
                  check_outliers=False)
assert panel._prices.notna().all().all()


class F8StrategyV3(F8Strategy):
    """F8 book (Cell 2) + D22/D25: a coin that is CLOSED (no FTMO price) or STALE (last quote > 10 min old) keeps its
    ACTUAL position (weight = position / equity -> $0 traded); the fresh coins are ranked among themselves, sized into
    the remaining gross, and offset the held coins' net so the whole book stays dollar-neutral. Fewer than 2 fresh
    coins -> the whole book holds. Overrides apply_risk entirely, so the default RiskConfig never clips (D27)."""

    def apply_risk(self, proposed, state, data):
        eq = state["equity"]
        cur = state["positions"] / eq if eq else state["positions"] * 0.0
        held = ((data.feature("closed").iloc[-1] > 0) | (data.feature("stale").iloc[-1] > 0)).reindex(cur.index)
        held = held.fillna(False).astype(bool)
        if not held.any():
            return proposed
        s = data.feature("f004").iloc[-1 - self.delay].reindex(cur.index)[~held].dropna()
        if len(s) < 2:
            return cur                                       # hold everything: $0 traded
        if self.scheme == "rank":
            base = s.rank() - s.rank().mean()
        else:
            k = min(3, len(s) // 2)
            base = self._slots(s, k) - self._slots(-s, k)
        base = base / base.abs().sum() if base.abs().sum() > 0 else base
        w_held = cur.where(held, 0.0)
        room = max(self.gross - w_held.abs().sum(), 0.0)
        w = w_held.add(base * room - w_held.sum() / len(s), fill_value=0.0)
        return w.reindex(cur.index).fillna(0.0)

    def __repr__(self):
        return super().__repr__().replace("F8Strategy(", "F8StrategyV3(hold=closed|stale>600s, risk=none, ")


# ---- 2. the four runs -----------------------------------------------------------------------------------------------
RUNS = {f"{sc}_d{d}": F8StrategyV3(sc, delay=d) for d in (0, 1) for sc in ("rank", "top3")}
R = {}
for name, strat in RUNS.items():
    t0 = time.time()
    R[name] = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=CAPITAL).run(start=g2[0])
    print(f"ran {name}: {repr(strat)}  [{time.time() - t0:.0f}s]")

# ---- 3. checks ------------------------------------------------------------------------------------------------------
px = panel._prices
held_mask = closed | stale
print()
for name, r in R.items():
    tr_held = int((r.trades.abs().where(held_mask) > 1e-6).sum().sum())
    gross_eng = r.gross_pnl
    gross_hand = (r.positions.shift(1) * (px / px.shift(1) - 1)).sum(axis=1)       # tripwire: positions x mid move
    diff = (gross_eng - gross_hand).iloc[1:].abs().max()
    print(f"[{name}] $ traded on closed/stale coin-bars: {tr_held} bars (must be 0) | "
          f"engine gross vs hand mid-to-mid: max |diff| ${diff:.6f} (must be ~0) | "
          f"max |net weight| {r.weights.sum(axis=1).abs().max():.3f}")
    assert tr_held == 0 and diff < 1e-4

# gap P&L at a reopening: one Saturday closure, ETH (rank_d0)
r = R["rank_d0"]
cl = closed["ETH"]; starts = cl[cl & ~cl.shift(1, fill_value=False)].index
t_close = starts[starts > pd.Timestamp("2022-06-01")][0]
t_last = px.index[px.index.get_loc(t_close) - 1]
t_open = cl.loc[t_close:][~cl.loc[t_close:]].index[0]
p0, p1 = prices2.loc[t_last, "ETH"], prices2.loc[t_open, "ETH"]
pos0 = r.positions.loc[t_last, "ETH"]
print(f"\ngap example ETH: last bar {t_last} pos ${pos0:,.0f} @ {p0:.2f} | closed {t_close} -> reopen {t_open} @ {p1:.2f} "
      f"({(p1 / p0 - 1) * 1e4:+.1f} bp) | positions during closure: "
      f"{sorted(set(r.positions.loc[t_close:t_open - BAR, 'ETH'].round(2)))} | gap P&L booked at reopen "
      f"${(r.positions.shift(1) * (px / px.shift(1) - 1)).loc[t_open, 'ETH']:,.2f} = pos x move ${pos0 * (p1 / p0 - 1):,.2f}")

# ---- 4. results -----------------------------------------------------------------------------------------------------
HPY = 24 * 365
rows = {}
for name, r in R.items():
    eq0 = r.equity_curve.shift(1)
    g_ret, n_ret = (r.gross_pnl / eq0).iloc[1:], r.returns.iloc[1:]
    trd = r.trades.abs()
    sp = (trd * half_bp2.reindex(trd.index) / 1e4).sum(axis=1)
    cm = trd.sum(axis=1) * COMM_BPS / 1e4
    sw = r.costs - sp - cm
    rows[name] = {
        "gross bp/h": g_ret.mean() * 1e4, "spread bp/h": (sp / eq0).mean() * 1e4, "comm bp/h": (cm / eq0).mean() * 1e4,
        "swap bp/h": (sw / eq0).mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
        "gross Sharpe": g_ret.mean() / g_ret.std() * np.sqrt(HPY), "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
        "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
        "turnover x/h": (trd.sum(axis=1) / eq0).mean(), "unfilled $": float(r.unfilled.abs().sum().sum()),
        "final equity $": r.equity_curve.iloc[-1],
    }
T = pd.DataFrame(rows)
print("\nTRAIN 2022-04-01 -> 2023-03-20, $100k, costs + liquidity on:")
print(T.round(3).to_string())
uf = pd.DataFrame({n: r.unfilled.abs().sum() for n, r in R.items()})
print("\nunfilled $ by coin (liquidity cap 1% of 20h median Binance volume):"); print(uf.round(0).to_string())

print("\nGROSS TRIPWIRE (mid-to-mid, zero cost), bp per hour of the book:")
for name, r in R.items():
    g = (r.gross_pnl / r.equity_curve.shift(1)).iloc[1:] * 1e4
    data_hygiene_row = f"  {name}: {g.mean():+.3f} bp/h (t {g.mean() / g.std() * np.sqrt(len(g)):+.2f}, n {len(g):,})"
    print(data_hygiene_row + ("   <-- ~0: no edge before costs" if abs(g.mean()) < 0.05 else ""))

# ---- 5. plot: gross vs net equity, same-bar runs ----------------------------------------------------------------------
import plotly.graph_objects as go
fig = go.Figure()
for i, name in enumerate(["rank_d0", "top3_d0"]):
    r = R[name]
    g_eq = CAPITAL * (1 + (r.gross_pnl / r.equity_curve.shift(1)).fillna(0)).cumprod()
    fig.add_trace(go.Scatter(x=g_eq.index, y=g_eq, name=f"{name} gross", line=dict(color=PAL[i], width=1.6)))
    fig.add_trace(go.Scatter(x=r.equity_curve.index, y=r.equity_curve, name=f"{name} net",
                             line=dict(color=PAL[i], width=1.6, dash="dot")))
fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
fig.update_layout(title=f"F8 on TRAIN (2022-04 -> 2023-03): gross {T.loc['gross bp/h', 'rank_d0']:+.2f} bp/h (rank), "
                        f"net {T.loc['net bp/h', 'rank_d0']:+.1f} bp/h after costs",
                  yaxis_title="equity, $ (log)", yaxis_type="log", legend=dict(orientation="h", y=1.1))
cellplot(fig, 4, "equity_gross_net")
