# === Cell 2 (rebuilt) — Strategy class: 12h hold + swap-dodge variants (skills/02-strategy.md) ===
# Why 12h: FTMO crypto commission is 0.0325%/side on notional = 6.50 bp round trip, FIXED per trade.
#   At a 1h hold that is 6.50 against a 9.71 bp gross edge -> 1.36x. The toll does not care how long
#   you hold, so the move has to be bigger.
# Why the dodge is REQUIRED, not optional (x097): 55.6% of 12h trades cross the daily rollover and
#   6.2% cross a Friday (charged triple) -> measured swap 5.59 bp, cost 12.38, edge/cost 4.50x FAILS.
#   Dodged: cost 6.79, edge/cost 8.20x. Whether the dodge damages the edge is what this cell sets up.
from backtest.strategy.base import Strategy

# ---- (a) can we LOCATE the rollover, or is the hour an assumption? ------------------------------
# #044 measured FTMO's server clock empirically as UTC+3h most weeks, UTC+2h ~Dec 8 - Mar 8, so
# server midnight = 21:00 UTC (22:00 in that winter window). The log says crypto's rollover leaves
# no spread signature; test that rather than take it on faith.
ftmo = pd.read_parquet(os.path.join(D, "ftmo_btcusd_1m_clockfixed.parquet"))
ftmo = ftmo[(ftmo.bid > 0) & (ftmo.ask > 0)]
ftmo["sp"] = ftmo.ask - ftmo.bid
byh = ftmo.groupby(ftmo.index.hour)["sp"].agg(["median", "mean", "count"])
peak = byh["mean"].idxmax()
print("FTMO BTCUSD spread by UTC hour (mean $):")
print("  " + "  ".join(f"{h:02d}:{byh['mean'][h]:.2f}" for h in range(24)))
print(f"  widest hour = {peak:02d}:00 UTC   ratio to median hour "
      f"{byh['mean'][peak]/byh['mean'].median():.2f}x")
print(f"  -> {'a signature exists' if byh['mean'][peak]/byh['mean'].median() > 1.5 else 'NO usable signature; the 21:00/22:00 UTC rollover stays an ASSUMPTION from #044'}")

# ---- (b) signal ---------------------------------------------------------------------------------
fund = pd.read_parquet(os.path.join(D, "btcusdt_funding_8h.parquet"))
fund["t"] = pd.to_datetime(fund["t"]).dt.floor("min")
sig = pd.merge_asof(src.sort_values("t"), fund.rename(columns={"t": "ft"}),
                    left_on="t", right_on="ft", direction="backward")   # PIT: last PUBLISHED rate
sig["ret"] = np.log(sig.c).diff()
sig["rv"] = sig.ret.rolling(288).std()
W = 8640
z = lambda s: (s - s.rolling(W, min_periods=W // 3).mean()) / s.rolling(W, min_periods=W // 3).std()
sig["F"] = z(sig.funding)
sig["tr"] = np.log(sig.c) - np.log(sig.c).shift(48)
sig["adv"] = -np.sign(sig.F) * sig.tr / (sig.rv * np.sqrt(48))
sig["fire"] = (sig.F < -1.5) & (sig.adv > 1.0)
sig = sig.set_index("t")

HOLD = 144                                    # 144 x 5 min = 12h
dates = pd.DatetimeIndex(panel.dates)
pos_of = {t: i for i, t in enumerate(dates)}
roll_h = np.array([22 if ((t.month, t.day) >= (12, 8) or (t.month, t.day) <= (3, 8)) else 21
                   for t in dates])
mins = ((roll_h - dates.hour.values) % 24) * 60 - dates.minute.values
mins = np.where(mins <= 0, mins + 1440, mins)
bars_to_roll = mins // 5                       # bars until the next rollover


def build(mode, floor_bars=0):
    """full   - always 12h, pays swap when it crosses (the reference)
       filter - only signals with a full 12h of room before the rollover (time-of-day selection!)
       trunc  - every signal, exit at min(12h, one bar before rollover)
       trunc6 - trunc but skip stubs with less than `floor_bars` of room"""
    w = pd.Series(0.0, index=dates)
    fires = [pos_of[t] for t in sig.index[sig.fire.fillna(False)] if t in pos_of]
    tr, busy = [], -1
    for i in fires:
        e = i + 1
        room = int(bars_to_roll[e]) - 1 if e < len(dates) else 0
        if e <= busy or e + 12 >= len(dates):
            continue
        if mode == "full":
            h = HOLD
        elif mode == "filter":
            if room < HOLD:
                continue
            h = HOLD
        else:
            if room < floor_bars:
                continue
            h = min(HOLD, room)
        if h < 12 or e + h >= len(dates):
            continue
        w.iloc[e:e + h] = 1.0
        tr.append((dates[e], dates[e + h], h, int(bars_to_roll[e]) <= h))
        busy = e + h
    return w.to_frame("BTCUSD"), tr


SPEC = [("full", 0), ("filter", 0), ("trunc", 0), ("trunc6", 72)]
wts, trades = {}, {}
print(f"\n{'variant':<9}{'trades':>8}{'/yr':>6}{'avg hold':>10}{'% crossing':>12}{'in mkt':>9}")
for m, fl in SPEC:
    wts[m], trades[m] = build(m, fl)
    t = trades[m]
    print(f"{m:<9}{len(t):>8}{len(t)/3.91:>6.0f}{np.mean([h for *_, h, _ in [(0,0,x[2],x[3]) for x in t]])*5/60:>9.1f}h"
          f"{np.mean([x[3] for x in t]):>11.0%}{wts[m].BTCUSD.mean():>9.2%}")

chg = {k: dates[np.r_[True, (v.BTCUSD.values[1:] != v.BTCUSD.values[:-1])]] for k, v in wts.items()}


class SqueezeAlpha(Strategy):
    """Long BTC after Binance BTC funding is unusually negative (crowd short) while price rises
    >=1 sigma against them over 4h. Hold up to 12h; dodge variants exit before the daily rollover."""
    rebalance_frequency = "daily"

    def __init__(self, weights, rb, tag):
        self._w, self._rb, self.tag = weights, rb, tag
        # NOT staticmethod. skills/02-strategy.md 2.3 prescribes that wrapper for CLASS-scope
        # assignment; at INSTANCE scope a plain function is not turned into a bound method, so it
        # was never needed - and a staticmethod object cannot be deep-copied, which is what
        # MultiPathEngine does once per fold ("cannot pickle 'staticmethod' object").
        self.rebalance_frequency = lambda d, _rb=rb: _rb.intersection(d)

    def generate_weights(self, data, t):
        if t not in self._w.index:
            return pd.Series(0.0, index=data.assets)
        return self._w.loc[t].reindex(data.assets).fillna(0.0)

    def __repr__(self):
        return f"SqueezeAlpha(tag={self.tag}, hold<={HOLD}, zf=-1.5, adv=1.0)"


strat = {k: SqueezeAlpha(wts[k], chg[k], k) for k in wts}
for k, s in strat.items():
    n = len(s.rebalance_frequency(dates))
    print(f"  {k:<8} {s!r}  rebalances {n:>5}  -> {len(dates)/n:.0f}x fewer engine calls")

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4))
ks = [m for m, _ in SPEC]
ax[0].bar(ks, [len(trades[k]) for k in ks], color=[PAL[0], PAL[1], PAL[3], PAL[2]])
for i, k in enumerate(ks):
    ax[0].text(i, len(trades[k]) + 3, f"{np.mean([x[3] for x in trades[k]]):.0%} cross", ha="center", fontsize=8)
ax[0].set_title("trades kept, and share still crossing the rollover"); ax[0].set_ylabel("trades")
ax[1].hist([x[2] * 5 / 60 for x in trades["trunc"]], bins=24, color=PAL[3], alpha=.75, label="trunc")
ax[1].hist([x[2] * 5 / 60 for x in trades["trunc6"]], bins=24, color=PAL[2], alpha=.75, label="trunc6")
ax[1].set_title("hold length under truncation"); ax[1].set_xlabel("hours"); ax[1].legend(fontsize=8)
for k, c in [("full", GRAY), ("filter", PAL[1])]:
    he = pd.Series([x[0].hour for x in trades[k]]).value_counts().reindex(range(24), fill_value=0)
    ax[2].plot(he.index, he.values, marker="o", ms=3, color=c, label=k)
ax[2].axvline(21, color=PAL[7], ls="--", lw=1.2)
ax[2].set_title("entry hour UTC (dashed = assumed rollover)"); ax[2].set_xlabel("hour UTC")
ax[2].legend(fontsize=8)
cellplot(fig, 2, "strategy_12h")
print(f"\nsignal bars {int(sig.fire.sum()):,}  |  'filter' keeps "
      f"{len(trades['filter'])/len(trades['full']):.0%} of the reference trades")
