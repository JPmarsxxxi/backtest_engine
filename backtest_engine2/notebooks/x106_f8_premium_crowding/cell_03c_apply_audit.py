# Cell 3c — Apply the audit decisions (D21 window from 2022-04-01 + NaN the later "panel wrong" bars,
# D22 no trade on a coin whose last FTMO quote is > 10 min old, D23 keep the panel price). Rebuilds the panel,
# the cost model and both books on the new window; re-prices the books.
PNL_START = pd.Timestamp("2022-04-01 01:00")
g2 = grid[grid >= PNL_START]

# D21: drop Jan-Mar 2022; the "panel wrong" bars that remain become NaN (untradable, no return across them, as D8)
A = pd.read_parquet(NB + r"\data\price_audit_TRAIN.parquet")
pw = A[(A.verdict == "PANEL wrong") & (A.t >= PNL_START)]
prices2 = prices.loc[g2].copy()
for _, r in pw.iterrows():
    prices2.loc[r.t, r.coin] = np.nan
print(f"window: {g2[0]} -> {g2[-1]} ({len(g2):,} bars, was {len(grid):,}) | 'panel wrong' bars set NaN: {len(pw)}")

# D22: stale quote = last valid FTMO tick > 10 min before the close, on a bar where the coin has a price
STALE_S = 600
stale = ((age.loc[g2] > STALE_S) & prices2.notna())
print(f"stale coin-bars: {int(stale.sum().sum())} | bars with >= 1 stale coin: {int(stale.any(axis=1).sum())} | "
      f"coins stale per such bar: {stale.sum(axis=1)[stale.any(axis=1)].value_counts().sort_index().to_dict()}")

live2 = prices2.notna()
feat2 = feat.loc[g2]
half_bp2 = half_bp.loc[g2]
assert int((half_bp2.isna() & live2).sum().sum()) == 0
vol2 = (volume.loc[g2] / prices2)
panel = DataPanel(prices=prices2, volume=vol2, features={"f004": feat2, "stale": stale.astype(float)},
                  specs={k: FieldSpec(missing="drop") for k in ("prices", "volume", "f004", "stale")},
                  check_outliers=False)
swap = FTMORolloverSwap(-SWAP_PCT, -SWAP_PCT, g2)
costs = CompositeCostModel([Commission(bps=COMM_BPS), RealizedSpread(half_bps=half_bp2), swap])


class F8StrategyV2(F8Strategy):
    """F8Strategy + D22: a coin whose last FTMO quote is stale keeps its previous target weight (no trade); the rest
    of the book is ranked among the fresh coins and sized so the whole book stays dollar-neutral at 100% gross."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prev = None

    def generate_weights(self, data, t):
        st = data.feature("stale").iloc[-1].reindex(data.assets).fillna(0.0) > 0
        fresh_w = super().generate_weights(data, t)              # ranks among eligible coins
        if not st.any() or self.prev is None:
            self.prev = fresh_w
            return fresh_w
        held = self.prev.reindex(data.assets).fillna(0.0).where(st, 0.0)
        s = data.feature("f004").iloc[-1 - self.delay].reindex(data.assets)[~st].dropna()
        if len(s) < 2:
            w = self.prev.reindex(data.assets).fillna(0.0)       # < 2 fresh coins: hold the WHOLE book, no trade
        else:
            r = s.rank()
            base = (r - r.mean()) if self.scheme == "rank" else (self._slots(s, min(3, len(s) // 2))
                                                                - self._slots(-s, min(3, len(s) // 2)))
            base = base / base.abs().sum() if base.abs().sum() > 0 else base
            room = max(self.gross - held.abs().sum(), 0.0)
            fresh = base * room - held.sum() / len(s)            # fresh coins also offset the held net -> book net 0
            w = held.add(fresh, fill_value=0.0)
        w = w.reindex(data.assets).fillna(0.0)
        self.prev = w
        return w

    def __repr__(self):
        return super().__repr__().replace("F8Strategy(", "F8StrategyV2(stale_hold=600s, ")


strats = {"rank": F8StrategyV2("rank"), "top3": F8StrategyV2("top3")}
W = {}
for name, s in strats.items():
    W[name] = pd.DataFrame({t: s.generate_weights(panel.as_of(t), t) for t in panel.dates}).T.reindex(columns=COINS).fillna(0.0)
    s.prev = None                                                # reset state before the engine uses it
    print(repr(s))

# checks: stale coins never traded; book net / gross
for name, w in W.items():
    dw = w.diff().abs()
    traded_stale = int((dw.where(stale) > 1e-12).sum().sum())
    g, n = w.abs().sum(axis=1), w.sum(axis=1)
    print(f"[{name}] trades on stale coin-bars: {traded_stale} (must be 0) | gross {g[g > 0].min():.3f}-{g.max():.3f} | "
          f"max |net| {n.abs().max():.3f} (must be ~0)")

# re-price the books on the new window
summ = {}
for name, w in W.items():
    dw = w.diff().abs()
    sp = (dw * half_bp2).sum(axis=1); cm = dw.sum(axis=1) * COMM_BPS
    sw = w.abs().sum(axis=1) * swap.mult * SWAP_PCT / 365 * 100
    summ[name] = pd.Series({"spread bp/h": sp.mean(), "commission bp/h": cm.mean(), "swap bp/h": sw.mean(),
                            "TOTAL bp/h": (sp + cm + sw).mean()})
S = pd.DataFrame(summ); S.loc["TOTAL bp/day"] = S.loc["TOTAL bp/h"] * 24
print("\ncost of the books on 2022-04 -> 2023-03 (bp of equity):"); print(S.round(2).to_string())

# plot: what the backtest window now contains, by coin x month
import plotly.graph_objects as go
ok = live2 & feat2.notna()
cov = ok.groupby(ok.index.to_period("M")).mean().T * 100
fig = go.Figure(go.Heatmap(z=cov.values, x=[str(m) for m in cov.columns], y=cov.index, zmin=0, zmax=100,
                           colorscale=[[0, "#f0efec"], [1, PAL[0]]], colorbar=dict(title="% hours")))
fig.update_layout(title=f"Backtest window after the audit: 2022-04 -> 2023-03, {int((ok.sum(axis=1) >= 6).sum()):,} "
                        f"tradable hours; {len(pw)} bad panel bars and {int(stale.sum().sum())} stale coin-bars handled",
                  yaxis=dict(autorange="reversed"))
cellplot(fig, 3, "window_after_audit")
grid = g2  # later cells use the post-audit window
