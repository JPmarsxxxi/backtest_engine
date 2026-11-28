# Cell 2 — Strategy class (stage 2; skill skills/02-strategy.md)
# Decisions: D10 rank-weighted AND top3/bottom3 side by side | D11 frozen spec, hourly, no turnover control
#            D12 same-bar fill headline (delay=1 stress run comes in Cell 4) | D13 100% gross, dollar-neutral
from backtest.strategy import Strategy


class F8Strategy(Strategy):
    """F8 = eda f004 (perp premium crowding, higher = less crowded long) at h1. Long high f004, short low f004.

    scheme "rank": every eligible coin, w ∝ rank − mean rank, scaled to `gross`.
    scheme "top3": equal weight long the top 3, short the bottom 3, middle coin(s) flat, scaled to `gross`.
    delay: bars between the f004 value used and t (0 = same bar, the frozen spec; 1 = stress test).
    Ranking is done among coins that have BOTH a price at t (engine-eligible) and an f004 value, so the book stays
    dollar-neutral when a coin drops out (the engine would otherwise zero it after the fact and unbalance the book).
    """
    rebalance_frequency = "daily"          # engine alias = every bar; the index is hourly -> every hour (D11)

    def __init__(self, scheme="rank", gross=1.0, delay=0, min_coins=6):
        assert scheme in ("rank", "top3")
        self.scheme, self.gross, self.delay, self.min_coins = scheme, gross, delay, min_coins

    def generate_weights(self, data, t):
        f = data.feature("f004")
        if len(f) <= self.delay:
            return pd.Series(0.0, index=data.assets)
        s = f.iloc[-1 - self.delay]                      # value knowable at bar END of t - delay (D5 re-stamp)
        s = s.reindex(data.assets).dropna()
        if len(s) < self.min_coins:
            return pd.Series(0.0, index=data.assets)     # flat: not enough coins to rank
        r = s.rank()
        if self.scheme == "rank":
            w = r - r.mean()
        else:
            w = self._slots(s, 3) - self._slots(-s, 3)
        if w.abs().sum() == 0:
            return pd.Series(0.0, index=data.assets)     # everything tied: no ranking, stay flat
        return (w / w.abs().sum() * self.gross).reindex(data.assets).fillna(0.0)

    @staticmethod
    def _slots(s, k):
        """D14: k long slots to the highest values; coins TIED at the boundary share the remaining slots equally."""
        kth = s.nlargest(k).min()
        above, tied = s > kth, s == kth
        out = above.astype(float)
        out[tied] = (k - above.sum()) / tied.sum()
        return out

    def __repr__(self):
        return (f"F8Strategy(feature=f004@cef9dc81, scheme={self.scheme!r}, gross={self.gross}, "
                f"delay={self.delay}, min_coins={self.min_coins}, rebalance='hourly')")


strats = {"rank": F8Strategy("rank"), "top3": F8Strategy("top3")}
for s in strats.values():
    print(repr(s))

# ---- weights at every bar (no engine yet: target weights only, ignoring drift between bars) ------------------
W = {}
for name, s in strats.items():
    rows = {t: s.generate_weights(panel.as_of(t), t) for t in panel.dates}
    W[name] = pd.DataFrame(rows).T.reindex(columns=COINS).fillna(0.0)

print()
for name, w in W.items():
    active = w.abs().sum(axis=1) > 0
    gross, net = w.abs().sum(axis=1)[active], w.sum(axis=1)[active]
    turn = w.diff().abs().sum(axis=1)[active]            # one-way turnover per hour, fraction of equity
    print(f"[{name}] active hours {int(active.sum()):,} of {len(w):,} | gross mean {gross.mean():.3f} | "
          f"net max |{net.abs().max():.1e}| | longs/hour {(w[active] > 0).sum(axis=1).mean():.2f}, "
          f"shorts/hour {(w[active] < 0).sum(axis=1).mean():.2f}")
    print(f"        turnover per hour: mean {turn.mean():.3f}, median {turn.median():.3f} "
          f"(= {turn.mean() * 24:.1f}x equity traded per day)")

t_show = [pd.Timestamp("2022-03-15 14:00"), pd.Timestamp("2022-09-07 03:00"), pd.Timestamp("2023-02-01 20:00")]
print("\nweights at three sample hours (f004 shown for reference):")
for t in t_show:
    print(pd.DataFrame({"f004": feat.loc[t], "w_rank": W["rank"].loc[t], "w_top3": W["top3"].loc[t]})
          .round(3).T.to_string(), f"  <- {t}\n")

# ---- plot: one week of weights, both schemes ---------------------------------------------------------------------
from plotly.subplots import make_subplots
import plotly.graph_objects as go
wk = slice("2022-09-05 01:00", "2022-09-12 00:00")
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("rank-weighted", "top-3 / bottom-3"))
for i, name in enumerate(["rank", "top3"], start=1):
    z = W[name].loc[wk].T
    fig.add_trace(go.Heatmap(z=z.values, x=z.columns, y=z.index, zmid=0, zmin=-0.34, zmax=0.34,
                             colorscale=[[0, DIV[2]], [0.5, DIV[1]], [1, DIV[0]]], showscale=(i == 1),
                             colorbar=dict(title="weight")), row=i, col=1)
t_rank = W["rank"].diff().abs().sum(axis=1).mean()
fig.update_layout(title=f"Hourly target weights, one week (Sep 2022): the book reshuffles every hour; "
                        f"mean one-way turnover {t_rank:.2f}x equity per hour (rank)")
fig.update_yaxes(autorange="reversed")
cellplot(fig, 2, "weights_week", height=560)
